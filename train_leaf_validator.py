"""
Train a dedicated Binary Plant-Leaf Validator CNN (Plant Leaf vs Non-Plant Leaf).

Uses fast, low-memory MobileNetV2 Transfer Learning:
  1. Extracts 1280-D MobileNetV2 bottleneck representations in a single pass (<700 MB RAM).
  2. Trains a regularized Dense binary classification head on real PlantVillage leaves (Class 1)
     vs. real CIFAR-100 non-leaf photos + crisp 224x224 documents/screenshots/diagrams (Class 0).
  3. Assembles and saves a single end-to-end Keras model accepting raw [0, 255] RGB images.

Outputs:
  - models/leaf_validator_model.keras
  - models/leaf_validator_metrics.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from config import (
    DATASET_DIR,
    IMAGE_SIZE,
    LEAF_VALIDATOR_METRICS_PATH,
    LEAF_VALIDATOR_MODEL_PATH,
    MODELS_DIR,
)

# Exclude CIFAR-100 tree-crown classes (47=maple, 52=oak, 56=palm, 59=pine, 96=willow)
CIFAR100_TREE_IDS = {47, 52, 56, 59, 96}


def _load_plant_leaf_positives(max_samples: int = 760, seed: int = 42) -> np.ndarray:
    """Load real PlantVillage leaf images evenly across all available classes."""
    rng = np.random.default_rng(seed)
    class_dirs = sorted([d for d in DATASET_DIR.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(
            f"No PlantVillage class folders found in {DATASET_DIR}. Download dataset first."
        )

    per_class = max(1, max_samples // len(class_dirs))
    images: List[np.ndarray] = []

    for cls_dir in class_dirs:
        files = sorted(
            f
            for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if not files:
            continue
        chosen = files[:per_class] if len(files) >= per_class else files
        for fpath in chosen:
            bgr = cv2.imread(str(fpath))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Apply mild downscale-upscale to 30% of positives to prevent resolution leakage
            if rng.random() < 0.30:
                low_res = cv2.resize(rgb, (48, 48), interpolation=cv2.INTER_AREA)
                rgb = cv2.resize(low_res, IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)
            else:
                rgb = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            images.append(rgb)

    arr = np.asarray(images, dtype=np.uint8)
    perm = rng.permutation(len(arr))
    return arr[perm]


def _generate_document_and_diagram_negatives(count: int = 200, seed: int = 42) -> np.ndarray:
    """Generate crisp 224x224 synthetic documents, screenshots, diagrams, and charts."""
    rng = np.random.default_rng(seed)
    samples: List[np.ndarray] = []

    for i in range(count):
        kind = i % 4
        if kind == 0:
            bg = int(rng.integers(230, 255))
            img = np.full((224, 224, 3), bg, dtype=np.uint8)
            cv2.rectangle(img, (14, 14), (210, 38), (30, 64, 120), -1)
            for y in range(52, 205, int(rng.integers(10, 16))):
                line_w = int(rng.integers(90, 195))
                shade = int(rng.integers(20, 80))
                cv2.rectangle(img, (16, y), (16 + line_w, y + 4), (shade, shade, shade), -1)
        elif kind == 1:
            img = np.full((224, 224, 3), (20, 24, 33), dtype=np.uint8)
            cv2.rectangle(img, (0, 0), (50, 224), (30, 36, 48), -1)
            for card_y in (16, 86, 156):
                cv2.rectangle(img, (62, card_y), (210, card_y + 54), (40, 48, 66), -1)
                cv2.rectangle(img, (72, card_y + 10), (145, card_y + 18), (96, 165, 250), -1)
                cv2.rectangle(img, (72, card_y + 28), (190, card_y + 34), (148, 163, 184), -1)
        elif kind == 2:
            img = np.full((224, 224, 3), 248, dtype=np.uint8)
            cv2.line(img, (32, 24), (32, 196), (40, 40, 40), 2)
            cv2.line(img, (32, 196), (204, 196), (40, 40, 40), 2)
            for bx in range(44, 190, 24):
                bh = int(rng.integers(30, 150))
                col = tuple(int(c) for c in rng.integers(40, 210, size=3))
                cv2.rectangle(img, (bx, 195 - bh), (bx + 14, 195), col, -1)
        else:
            img = np.full((224, 224, 3), tuple(int(c) for c in rng.integers(150, 240, size=3)), dtype=np.uint8)
            for _ in range(int(rng.integers(4, 10))):
                p1 = (int(rng.integers(0, 180)), int(rng.integers(0, 180)))
                p2 = (p1[0] + int(rng.integers(25, 90)), p1[1] + int(rng.integers(25, 90)))
                col = tuple(int(c) for c in rng.integers(0, 230, size=3))
                cv2.rectangle(img, p1, p2, col, -1)
        samples.append(img)

    return np.asarray(samples, dtype=np.uint8)


def _load_cifar100_arrays() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    local_dir = Path.home() / ".keras" / "datasets" / "cifar-100-python"
    if (local_dir / "train").exists() and (local_dir / "test").exists():
        with open(local_dir / "train", "rb") as f:
            tr = pickle.load(f, encoding="bytes")
        with open(local_dir / "test", "rb") as f:
            te = pickle.load(f, encoding="bytes")
        x_tr = tr[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        y_tr = np.asarray(tr[b"fine_labels"], dtype=np.int32)
        x_te = te[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        y_te = np.asarray(te[b"fine_labels"], dtype=np.int32)
        return x_tr, y_tr, x_te, y_te

    (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.cifar100.load_data(label_mode="fine")
    return x_tr, y_tr.flatten(), x_te, y_te.flatten()


def _load_non_leaf_negatives(total_count: int = 760, seed: int = 42) -> np.ndarray:
    """Load real CIFAR-100 non-leaf images + crisp synthetic documents/screenshots/diagrams."""
    rng = np.random.default_rng(seed)
    x_tr, y_tr, x_te, y_te = _load_cifar100_arrays()
    x_all = np.concatenate([x_tr, x_te], axis=0)
    y_all = np.concatenate([y_tr, y_te], axis=0)

    mask = ~np.isin(y_all, list(CIFAR100_TREE_IDS))
    x_filtered = x_all[mask]

    doc_count = min(200, total_count // 4)
    cifar_count = total_count - doc_count

    chosen_idx = rng.choice(len(x_filtered), size=cifar_count, replace=False)
    cifar_resized = np.asarray(
        [cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_CUBIC) for img in x_filtered[chosen_idx]],
        dtype=np.uint8,
    )
    del x_tr, y_tr, x_te, y_te, x_all, y_all, x_filtered
    gc.collect()

    doc_samples = _generate_document_and_diagram_negatives(count=doc_count, seed=seed)
    combined = np.concatenate([cifar_resized, doc_samples], axis=0)
    perm = rng.permutation(len(combined))
    return combined[perm]


def _extract_mobilenet_features(
    base_extractor: tf.keras.Model, x_uint8: np.ndarray, batch_size: int = 32
) -> np.ndarray:
    """Compute MobileNetV2 global-average-pooled features in small batches to keep RAM <650MB."""
    feats: List[np.ndarray] = []
    for start in range(0, len(x_uint8), batch_size):
        batch = x_uint8[start : start + batch_size].astype(np.float32)
        batch = (batch / 127.5) - 1.0
        emb = base_extractor.predict(batch, verbose=0)
        feats.append(emb)
    return np.concatenate(feats, axis=0)


def train_validator(epochs: int = 12, batch_size: int = 32) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pos_imgs = _load_plant_leaf_positives(max_samples=760)
    neg_imgs = _load_non_leaf_negatives(total_count=len(pos_imgs))

    x_all = np.concatenate([neg_imgs, pos_imgs], axis=0)
    y_all = np.concatenate(
        [np.zeros(len(neg_imgs), dtype=np.float32), np.ones(len(pos_imgs), dtype=np.float32)],
        axis=0,
    )
    del pos_imgs, neg_imgs
    gc.collect()

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(x_all))
    x_all, y_all = x_all[perm], y_all[perm]

    split = int(0.8 * len(x_all))
    x_train_u8, y_train = x_all[:split], y_all[:split]
    x_val_u8, y_val = x_all[split:], y_all[split:]
    del x_all, y_all
    gc.collect()

    print(
        f"[Validator Train] Extracting MobileNetV2 embeddings | "
        f"Train={len(x_train_u8)} | Val={len(x_val_u8)}"
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        pooling="avg",
        weights="imagenet",
    )
    base_model.trainable = False

    train_emb = _extract_mobilenet_features(base_model, x_train_u8, batch_size=batch_size)
    val_emb = _extract_mobilenet_features(base_model, x_val_u8, batch_size=batch_size)
    del x_train_u8, x_val_u8
    gc.collect()

    # Train lightweight binary classification head on extracted embeddings
    head_in = tf.keras.Input(shape=(train_emb.shape[1],))
    h = tf.keras.layers.BatchNormalization()(head_in)
    h = tf.keras.layers.Dropout(0.3)(h)
    h = tf.keras.layers.Dense(96, activation="relu")(h)
    h = tf.keras.layers.Dropout(0.2)(h)
    head_out = tf.keras.layers.Dense(1, activation="sigmoid")(h)
    head_model = tf.keras.Model(inputs=head_in, outputs=head_out)
    head_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    history = head_model.fit(
        train_emb,
        y_train,
        validation_data=(val_emb, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
        ],
        verbose=1,
    )

    val_probs = head_model.predict(val_emb, batch_size=batch_size, verbose=0).flatten()
    val_preds = (val_probs >= 0.5).astype(int)
    y_val_int = y_val.astype(int)

    acc = float(accuracy_score(y_val_int, val_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y_val_int, val_preds, average="binary", zero_division=0)
    cm = confusion_matrix(y_val_int, val_preds).tolist()

    # Assemble single end-to-end Keras model accepting [0, 255] RGB images
    full_in = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="validator_rgb_input")
    scaled = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(full_in)
    features = base_model(scaled, training=False)
    full_out = head_model(features)
    full_model = tf.keras.Model(inputs=full_in, outputs=full_out, name="AgroVision_Leaf_Validator_BinaryCNN")
    full_model.save(str(LEAF_VALIDATOR_MODEL_PATH))

    metrics = {
        "architecture": "MobileNetV2 Binary Classifier (Plant Leaf vs Non-Plant Leaf)",
        "classes": ["Non-Plant Leaf", "Plant Leaf"],
        "train_samples": int(len(train_emb)),
        "val_samples": int(len(val_emb)),
        "epochs_completed": len(history.history.get("accuracy", [])),
        "val_accuracy": round(acc, 4),
        "val_precision": round(float(prec), 4),
        "val_recall": round(float(rec), 4),
        "val_f1": round(float(f1), 4),
        "confusion_matrix": cm,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    with open(LEAF_VALIDATOR_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[Validator Train] Saved {LEAF_VALIDATOR_MODEL_PATH} | "
        f"Val Acc={acc*100:.2f}% | Precision={prec*100:.2f}% | Recall={rec*100:.2f}%"
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Binary Plant Leaf Validator CNN.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train_validator(epochs=args.epochs, batch_size=args.batch_size)
