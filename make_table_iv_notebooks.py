import json
from pathlib import Path


OUT_DIR = Path("notebooks")
OUT_DIR.mkdir(exist_ok=True)


def md(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip().splitlines(True),
    }


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip().splitlines(True),
    }


COMMON_INTRO = """
# Reproduce Table IV - {title}

Notebook này train/test backbone `{model_name}` cho bài toán existing applications/source-domain classification trong Table IV.

Quy trình:

1. Mount Google Drive.
2. Đọc các file Feather trong folder `concat`: `train_source_*.feather`, `val_raw_*.feather`, `test_raw_*.feather`.
3. Với mỗi byte size `128, 256, 512`, reshape dữ liệu thành flow tensor `1 x 20 x K`.
4. Train 5 lần với các seed khác nhau.
5. Lưu checkpoint tốt nhất theo validation accuracy.
6. Test trên `test_raw_K.feather`.
7. Xuất bảng gồm `Feature Extractor`, `Nb of Features`, `Accuracy (%)`, `Avg. prediction time per flow (ms)`.

Lưu ý: Table IV gốc dùng `32, 256, 512`; notebook này dùng `128, 256, 512` theo dataset bạn chuẩn bị.
"""


SETUP_CODE = r"""
# Colab setup
from google.colab import drive
drive.mount('/content/drive')

!pip -q install pyarrow timm scikit-learn
"""


CONFIG_CODE = r"""
from pathlib import Path
import os
import re
import time
import math
import json
import random
import warnings
import gc

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import accuracy_score

try:
    import timm
except ImportError as exc:
    raise RuntimeError("Please run the setup cell first: pip install timm pyarrow scikit-learn") from exc


# =========================
# Paths - edit these if your Drive folder is different
# =========================
DATA_DIR = Path("/content/drive/MyDrive/DAQUIC/concat")
OUTPUT_ROOT = Path("/content/drive/MyDrive/DAQUIC/table_iv_runs")

# Expected files:
# DATA_DIR/train_source_128.feather
# DATA_DIR/val_raw_128.feather
# DATA_DIR/test_raw_128.feather
# and similarly for 256, 512.

MODEL_NAME = "{model_name}"
MODEL_TITLE = "{title}"
BYTE_SIZES = [128, 256, 512]

NUM_PACKETS = 20
N_RUNS = 5
SEEDS = [42, 43, 44, 45, 46]

BATCH_SIZE = 64
EPOCHS = 30
PATIENCE = 8
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
NUM_WORKERS = 2
PIN_MEMORY = True
USE_AMP = True

# Keep this as None for the closest payload shape: 1 x 20 x K.
# If a backbone complains about small spatial size, set RESIZE_HEIGHT = 64.
RESIZE_HEIGHT = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RUN_DIR = OUTPUT_ROOT / MODEL_NAME
CKPT_DIR = RUN_DIR / "checkpoints"
HISTORY_DIR = RUN_DIR / "history"
for p in [RUN_DIR, CKPT_DIR, HISTORY_DIR]:
    p.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)
print("Data dir:", DATA_DIR)
print("Output dir:", RUN_DIR)
"""


DATA_CODE = r"""
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def natural_key(col):
    s = str(col)
    nums = re.findall(r"\d+", s)
    if nums:
        return (0, int(nums[-1]), s)
    return (1, s)


def detect_column(df, candidates):
    lowered = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    for c in df.columns:
        name = str(c).lower()
        if any(cand.lower() in name for cand in candidates):
            return c
    return None


def detect_label_col(df):
    col = detect_column(df, ["label", "labels", "class", "target", "category", "y"])
    if col is not None:
        return col
    raise ValueError(
        "Could not detect label column. Please rename it to label/class/category/y, "
        "or set LABEL_COL manually in load_feather_as_flows()."
    )


def detect_flow_col(df):
    return detect_column(df, ["flow_id", "flowid", "flow", "fid"])


def parse_byte_series(s):
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype("float32")

    text = s.astype(str).str.strip()
    numeric = pd.to_numeric(text, errors="coerce")
    nan_ratio = float(numeric.isna().mean())
    if nan_ratio < 0.05:
        return numeric.astype("float32")

    def parse_one(v):
        if v is None:
            return 0.0
        v = str(v).strip()
        if v == "" or v.lower() == "nan":
            return 0.0
        try:
            if re.fullmatch(r"[0-9a-fA-F]{1,2}", v):
                return float(int(v, 16))
            return float(v)
        except Exception:
            return 0.0

    return text.map(parse_one).astype("float32")


def load_feather_as_flows(path, byte_size, num_packets=20, label_col=None, flow_col=None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_feather(path)
    label_col = label_col or detect_label_col(df)
    flow_col = flow_col if flow_col is not None else detect_flow_col(df)

    ignored = {label_col}
    if flow_col is not None:
        ignored.add(flow_col)

    feature_cols = [c for c in df.columns if c not in ignored]
    feature_cols = sorted(feature_cols, key=natural_key)
    if len(feature_cols) < byte_size:
        warnings.warn(f"{path.name}: found only {len(feature_cols)} feature columns, expected {byte_size}.")
    feature_cols = feature_cols[:byte_size]

    feature_frame = pd.DataFrame({c: parse_byte_series(df[c]) for c in feature_cols})
    feature_frame = feature_frame.fillna(0).clip(0, 255) / 255.0
    packet_x = feature_frame.to_numpy(dtype=np.float32, copy=False)
    packet_y = df[label_col].to_numpy()

    xs, ys, flow_ids = [], [], []
    if flow_col is not None:
        groups = df.groupby(flow_col, sort=False).indices
        iterator = groups.items()
    else:
        warnings.warn(f"{path.name}: no flow_id column detected; assuming every {num_packets} rows are one flow.")
        n_groups = len(df) // num_packets
        iterator = ((i, np.arange(i * num_packets, (i + 1) * num_packets)) for i in range(n_groups))

    for fid, idx in iterator:
        idx = np.asarray(idx)
        take = idx[:num_packets]
        arr = packet_x[take]
        if len(arr) < num_packets:
            pad = np.zeros((num_packets - len(arr), len(feature_cols)), dtype=np.float32)
            arr = np.vstack([arr, pad])
        xs.append(arr[None, :, :])
        ys.append(packet_y[take[0]])
        flow_ids.append(fid)

    x = np.stack(xs).astype(np.float32)
    y = np.asarray(ys)
    return x, y, np.asarray(flow_ids), {"label_col": str(label_col), "flow_col": None if flow_col is None else str(flow_col), "feature_cols": [str(c) for c in feature_cols]}


class FlowDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def remap_labels(train_y, val_y, test_y):
    labels = sorted(set(train_y.tolist()) | set(val_y.tolist()) | set(test_y.tolist()))
    class_to_idx = {label: i for i, label in enumerate(labels)}
    def map_array(y):
        return np.asarray([class_to_idx[v] for v in y], dtype=np.int64)
    return map_array(train_y), map_array(val_y), map_array(test_y), class_to_idx


def make_loaders(byte_size):
    train_path = DATA_DIR / f"train_source_{byte_size}.feather"
    val_path = DATA_DIR / f"val_raw_{byte_size}.feather"
    test_path = DATA_DIR / f"test_raw_{byte_size}.feather"

    train_x, train_y, train_flow_ids, meta_train = load_feather_as_flows(train_path, byte_size, NUM_PACKETS)
    val_x, val_y, val_flow_ids, meta_val = load_feather_as_flows(val_path, byte_size, NUM_PACKETS)
    test_x, test_y, test_flow_ids, meta_test = load_feather_as_flows(test_path, byte_size, NUM_PACKETS)

    train_y, val_y, test_y, class_to_idx = remap_labels(train_y, val_y, test_y)

    train_ds = FlowDataset(train_x, train_y)
    val_ds = FlowDataset(val_x, val_y)
    test_ds = FlowDataset(test_x, test_y)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    meta = {
        "byte_size": byte_size,
        "num_classes": len(class_to_idx),
        "class_to_idx": {str(k): int(v) for k, v in class_to_idx.items()},
        "train_flows": len(train_ds),
        "val_flows": len(val_ds),
        "test_flows": len(test_ds),
        "train_meta": meta_train,
        "val_meta": meta_val,
        "test_meta": meta_test,
    }

    print(json.dumps({k: v for k, v in meta.items() if k not in ["train_meta", "val_meta", "test_meta"]}, indent=2))
    return train_loader, val_loader, test_loader, meta
"""


SANITY_CODE = r"""
def inspect_feather_file(path):
    df = pd.read_feather(path)
    label_col = detect_label_col(df)
    flow_col = detect_flow_col(df)
    feature_cols = [c for c in df.columns if c not in {label_col, flow_col}]

    print(f"\n=== {Path(path).name} ===")
    print("shape:", df.shape)
    print("label_col:", label_col)
    print("flow_col:", flow_col)
    print("num_feature_cols:", len(feature_cols))
    print("first_feature_cols:", feature_cols[:5])
    print("last_feature_cols:", feature_cols[-5:])
    print("packet label distribution:", df[label_col].value_counts().sort_index().to_dict())

    if flow_col is not None:
        gsize = df.groupby(flow_col).size()
        flow_labels = df.groupby(flow_col)[label_col].first()
        mixed = df.groupby(flow_col)[label_col].nunique()
        print("unique_flows:", df[flow_col].nunique())
        print("group_size_counts:", gsize.value_counts().sort_index().to_dict())
        print("mixed_label_flows:", int((mixed > 1).sum()))
        print("flow label distribution:", flow_labels.value_counts().sort_index().to_dict())


for byte_size in BYTE_SIZES:
    for split_name in ["train_source", "val_raw", "test_raw"]:
        inspect_feather_file(DATA_DIR / f"{split_name}_{byte_size}.feather")
"""


MODEL_CODE = r"""
class ConvBNLeaky(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DarkResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.block = nn.Sequential(
            ConvBNLeaky(channels, hidden, 1),
            ConvBNLeaky(hidden, channels, 3),
        )

    def forward(self, x):
        return x + self.block(x)


class DarkNet53Backbone(nn.Module):
    def __init__(self, in_chans=1):
        super().__init__()
        layers = [ConvBNLeaky(in_chans, 32, 3)]
        channels = 32
        for out_ch, n_blocks in [(64, 1), (128, 2), (256, 8), (512, 8), (1024, 4)]:
            layers.append(ConvBNLeaky(channels, out_ch, 3, stride=2))
            layers.extend([DarkResidual(out_ch) for _ in range(n_blocks)])
            channels = out_ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.num_features = 1024

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class PayloadClassifier(nn.Module):
    def __init__(self, model_name, num_classes, byte_size, resize_height=None):
        super().__init__()
        self.model_name = model_name
        self.byte_size = byte_size
        self.resize_height = resize_height

        if model_name == "darknet53":
            self.backbone = DarkNet53Backbone(in_chans=1)
            in_features = self.backbone.num_features
        else:
            self.backbone = timm.create_model(
                model_name,
                pretrained=False,
                in_chans=1,
                num_classes=0,
                global_pool="avg",
            )
            in_features = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        if self.resize_height is not None:
            x = F.interpolate(x, size=(self.resize_height, self.byte_size), mode="bilinear", align_corners=False)
        features = self.backbone(x)
        return self.head(features)


def build_model(num_classes, byte_size):
    model = PayloadClassifier(
        model_name=MODEL_NAME,
        num_classes=num_classes,
        byte_size=byte_size,
        resize_height=RESIZE_HEIGHT,
    )
    return model.to(DEVICE)
"""


TRAIN_CODE = r"""
def train_one_epoch(model, loader, criterion, optimizer, scaler=None):
    model.train()
    total_loss = 0.0
    y_true, y_pred = [], []

    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(USE_AMP and DEVICE == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)

        if scaler is not None and DEVICE == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item()) * len(y)
        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(logits.argmax(1).detach().cpu().numpy().tolist())

    return total_loss / len(loader.dataset), accuracy_score(y_true, y_pred)


@torch.no_grad()
def evaluate(model, loader, criterion=None, measure_time=False):
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []
    elapsed = 0.0
    n_timed = 0

    if measure_time:
        warm_batches = min(5, len(loader))
        for i, (x, _) in enumerate(loader):
            if i >= warm_batches:
                break
            x = x.to(DEVICE, non_blocking=True)
            _ = model(x)
        if DEVICE == "cuda":
            torch.cuda.synchronize()

    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        if measure_time and DEVICE == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter() if measure_time else None
        logits = model(x)
        if measure_time and DEVICE == "cuda":
            torch.cuda.synchronize()
        if measure_time:
            elapsed += time.perf_counter() - start
            n_timed += len(y)

        if criterion is not None:
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * len(y)

        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(logits.argmax(1).detach().cpu().numpy().tolist())

    loss = total_loss / len(loader.dataset) if criterion is not None else math.nan
    acc = accuracy_score(y_true, y_pred)
    ms_per_flow = (elapsed / max(1, n_timed)) * 1000 if measure_time else math.nan
    return loss, acc, ms_per_flow


def fit_one_run(byte_size, seed):
    set_seed(seed)
    train_loader, val_loader, test_loader, meta = make_loaders(byte_size)

    model = build_model(num_classes=meta["num_classes"], byte_size=byte_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and DEVICE == "cuda"))

    ckpt_path = CKPT_DIR / f"{MODEL_NAME}_{byte_size}_seed{seed}_best.pt"
    history = []
    best_val_acc = -1.0
    best_epoch = -1
    patience_left = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_acc, _ = evaluate(model, val_loader, criterion, measure_time=False)

        row = {
            "model": MODEL_NAME,
            "byte_size": byte_size,
            "seed": seed,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(row)
        print(f"[{MODEL_TITLE} | {byte_size} bytes | seed {seed}] epoch {epoch:03d} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_left = PATIENCE
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_val_acc": best_val_acc,
                    "meta": meta,
                    "config": {
                        "model_name": MODEL_NAME,
                        "byte_size": byte_size,
                        "num_packets": NUM_PACKETS,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "resize_height": RESIZE_HEIGHT,
                    },
                },
                ckpt_path,
            )
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {epoch}; best epoch = {best_epoch}")
                break

    pd.DataFrame(history).to_csv(HISTORY_DIR / f"{MODEL_NAME}_{byte_size}_seed{seed}_history.csv", index=False)

    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, ms_per_flow = evaluate(model, test_loader, criterion, measure_time=True)

    result = {
        "Feature Extractor": MODEL_TITLE,
        "Nb of Features": byte_size,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "Accuracy (%)": test_acc * 100,
        "Avg. prediction time per flow (ms)": ms_per_flow,
        "checkpoint": str(ckpt_path),
        "train_flows": meta["train_flows"],
        "val_flows": meta["val_flows"],
        "test_flows": meta["test_flows"],
        "num_classes": meta["num_classes"],
    }

    del model, train_loader, val_loader, test_loader
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return result
"""


RUN_CODE = r"""
all_results = []

for byte_size in BYTE_SIZES:
    for seed in SEEDS[:N_RUNS]:
        result = fit_one_run(byte_size, seed)
        all_results.append(result)
        pd.DataFrame(all_results).to_csv(RUN_DIR / f"raw_results_{MODEL_NAME}.csv", index=False)

raw_results = pd.DataFrame(all_results)
raw_results
"""


SUMMARY_CODE = r"""
summary = (
    raw_results
    .groupby(["Feature Extractor", "Nb of Features"], as_index=False)
    .agg(
        **{
            "Accuracy (%)": ("Accuracy (%)", "mean"),
            "Accuracy std (%)": ("Accuracy (%)", "std"),
            "Avg. prediction time per flow (ms)": ("Avg. prediction time per flow (ms)", "mean"),
            "Prediction time std (ms)": ("Avg. prediction time per flow (ms)", "std"),
            "runs": ("seed", "count"),
        }
    )
)

summary["Accuracy (%)"] = summary["Accuracy (%)"].round(2)
summary["Accuracy std (%)"] = summary["Accuracy std (%)"].round(2)
summary["Avg. prediction time per flow (ms)"] = summary["Avg. prediction time per flow (ms)"].round(3)
summary["Prediction time std (ms)"] = summary["Prediction time std (ms)"].round(3)

summary_path = RUN_DIR / f"table_iv_like_{MODEL_NAME}.csv"
raw_path = RUN_DIR / f"raw_results_{MODEL_NAME}.csv"
summary.to_csv(summary_path, index=False)
raw_results.to_csv(raw_path, index=False)

print("Saved summary:", summary_path)
print("Saved raw results:", raw_path)
summary
"""


CHECK_CODE = r"""
# Optional: inspect checkpoints and histories saved in Drive
print("Checkpoints:")
for p in sorted(CKPT_DIR.glob("*.pt")):
    print(p)

print("\nHistory CSV files:")
for p in sorted(HISTORY_DIR.glob("*.csv")):
    print(p)
"""


def make_notebook(model_name, title, filename):
    cells = [
        md(COMMON_INTRO.format(model_name=model_name, title=title)),
        md("## 1. Mount Drive va cai dependency"),
        code(SETUP_CODE),
        md("## 2. Cau hinh thi nghiem"),
        code(CONFIG_CODE.format(model_name=model_name, title=title)),
        md("## 3. Load Feather va tao tensor flow"),
        code(DATA_CODE),
        md("## 3b. Kiem tra nhanh dataset truoc khi train"),
        code(SANITY_CODE),
        md("## 4. Dinh nghia model\n\nHead classifier duoc dat theo paper: `Linear(..., 256) -> ReLU -> Dropout -> Linear(256, num_classes)`. Voi dataset 3 category thi `num_classes = 3`."),
        code(MODEL_CODE),
        md("## 5. Train, validate, test va do thoi gian inference"),
        code(TRAIN_CODE),
        md("## 6. Chay 5 lan cho 128/256/512 bytes"),
        code(RUN_CODE),
        md("## 7. Xuat bang ket qua giong Table IV"),
        code(SUMMARY_CODE),
        md("## 8. Kiem tra file da luu"),
        code(CHECK_CODE),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = OUT_DIR / filename
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    outputs = [
        make_notebook("resnet50", "ResNet50", "table_iv_resnet50.ipynb"),
        make_notebook("mobilevitv2_050", "MobileViTv2_050", "table_iv_mobilevitv2_050.ipynb"),
        make_notebook("darknet53", "DarkNet53", "table_iv_darknet53.ipynb"),
    ]
    for path in outputs:
        print(path)
