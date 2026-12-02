"""
Real TensorFlow/Keras CNN training pipeline for the PlantVillage dataset.

Supports two real data sources:
  1. Local directory (`data/plantvillage/<class_name>/*.jpg`) — standard Kaggle / GitHub PlantVillage folder structure
  2. TensorFlow Datasets (`--source tfds`) — downloads official `plant_village` dataset

Uses fast single-pass MobileNetV2 bottleneck extraction + regularized classification head training,
then saves the unified end-to-end Keras model accepting [0, 255] RGB images.

Outputs:
  - models/plant_disease_model.keras
  - models/class_indices.json
  - models/training_metrics.json  (real validation accuracy, loss, epoch curves, sample counts)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

from config import (
    CLASS_INDICES_PATH,
    DATASET_DIR,
    IMAGE_SIZE,
    MODEL_PATH,
    MODELS_DIR,
    SAMPLE_IMAGES_DIR,
    TRAINING_METRICS_PATH,
)


def load_local_dataset(
    dataset_dir: Path, batch_size: int, val_split: float = 0.2, seed: int = 42
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str], int, int]:
    """Load PlantVillage folders via tf.keras.utils.image_dataset_from_directory."""
    if not dataset_dir.exists() or not any(p.is_dir() for p in dataset_dir.iterdir()):
        raise FileNotFoundError(
            f"PlantVillage directory '{dataset_dir}' is missing or has no class subdirectories.\n"
            "See README.md for PlantVillage dataset setup instructions, or run with '--source tfds'."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        str(dataset_dir),
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        str(dataset_dir),
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="int",
    )
    class_names = list(train_ds.class_names)

    total_images = 0
    for cls in class_names:
        cls_dir = dataset_dir / cls
        total_images += sum(
            1
            for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )

    val_count = int(round(total_images * val_split))
    train_count = max(0, total_images - val_count)
    return train_ds.prefetch(2), val_ds.prefetch(2), class_names, train_count, val_count


def load_tfds_dataset(
    batch_size: int, max_per_class: int = 0
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str], int, int]:
    """Load official PlantVillage dataset using tensorflow_datasets."""
    import tensorflow_datasets as tfds

    ds, info = tfds.load(
        "plant_village",
        split="train",
        with_info=True,
        as_supervised=True,
    )
    class_names = list(info.features["label"].names)
    total_available = int(info.splits["train"].num_examples)

    def _preprocess(image, label):
        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32)
        return image, label

    ds = ds.shuffle(min(10000, total_available), seed=42)
    if max_per_class and max_per_class > 0:
        ds = ds.take(max_per_class * len(class_names))
        total_available = max_per_class * len(class_names)

    train_size = int(total_available * 0.8)
    val_size = total_available - train_size
    train_ds = ds.take(train_size).map(_preprocess).batch(batch_size).prefetch(2)
    val_ds = ds.skip(train_size).map(_preprocess).batch(batch_size).prefetch(2)
    return train_ds, val_ds, class_names, train_size, val_size


def export_sample_test_images(dataset_dir: Path, class_names: List[str], max_samples: int = 9) -> None:
    """Copy a few real PlantVillage validation images into data/samples/ for quick testing."""
    if not dataset_dir.exists():
        return
    SAMPLE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    preferred = [
        "Apple___Apple_scab",
        "Apple___healthy",
        "Corn_(maize)___Common_rust_",
        "Grape___Black_rot",
        "Potato___Early_blight",
        "Potato___healthy",
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___healthy",
    ]
    chosen = [c for c in preferred if c in class_names]
    for cls in chosen[:max_samples]:
        cls_dir = dataset_dir / cls
        if not cls_dir.exists():
            continue
        files = sorted(
            f for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if files:
            src = files[-1]
            dst = SAMPLE_IMAGES_DIR / f"{cls}{src.suffix.lower()}"
            if not dst.exists():
                shutil.copy2(src, dst)


def _extract_features_from_dataset(
    base_model: tf.keras.Model, ds: tf.data.Dataset, augment_flip: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    feats: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for batch_imgs, batch_lbls in ds:
        imgs_f32 = tf.cast(batch_imgs, tf.float32)
        scaled = (imgs_f32 / 127.5) - 1.0
        emb = base_model.predict(scaled, verbose=0)
        feats.append(emb)
        labels.append(batch_lbls.numpy())
        if augment_flip:
            flipped = tf.image.flip_left_right(imgs_f32)
            scaled_flip = (flipped / 127.5) - 1.0
            emb_flip = base_model.predict(scaled_flip, verbose=0)
            feats.append(emb_flip)
            labels.append(batch_lbls.numpy())
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def train_model(
    source: str = "local",
    dataset_dir: Path = DATASET_DIR,
    epochs: int = 25,
    batch_size: int = 32,
    max_per_class: int = 0,
) -> Dict[str, object]:
    """Train the PlantVillage CNN and persist model, class mapping, and real evaluation metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if source == "local":
        train_ds, val_ds, class_names, train_count, val_count = load_local_dataset(
            dataset_dir, batch_size=batch_size
        )
        dataset_label = f"PlantVillage (Local: {dataset_dir.name})"
    elif source == "tfds":
        train_ds, val_ds, class_names, train_count, val_count = load_tfds_dataset(
            batch_size=batch_size, max_per_class=max_per_class
        )
        dataset_label = "PlantVillage (TensorFlow Datasets)"
    else:
        raise ValueError(f"Unsupported dataset source: {source}")

    num_classes = len(class_names)
    if num_classes < 2:
        raise ValueError(f"Expected at least 2 classes for classification, found {num_classes}.")

    print(f"[Train] Extracting MobileNetV2 features | Classes: {num_classes} | Train: {train_count} | Val: {val_count}")
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        pooling="avg",
        weights="imagenet",
    )
    base_model.trainable = False

    train_emb, train_y = _extract_features_from_dataset(base_model, train_ds, augment_flip=True)
    val_emb, val_y = _extract_features_from_dataset(base_model, val_ds, augment_flip=False)
    gc.collect()

    head_in = tf.keras.Input(shape=(train_emb.shape[1],))
    x = tf.keras.layers.BatchNormalization()(head_in)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    head_out = tf.keras.layers.Dense(num_classes, activation="softmax", name="disease_probs")(x)
    head_model = tf.keras.Model(inputs=head_in, outputs=head_out)

    head_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]

    history = head_model.fit(
        train_emb,
        train_y,
        validation_data=(val_emb, val_y),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    val_loss, val_acc = head_model.evaluate(val_emb, val_y, verbose=0)

    # Assemble unified end-to-end model accepting [0, 255] RGB images
    full_in = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="leaf_rgb_input")
    scaled = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(full_in)
    features = base_model(scaled, training=False)
    full_out = head_model(features)
    full_model = tf.keras.Model(inputs=full_in, outputs=full_out, name="AgroVision_MobileNetV2_CNN")
    full_model.save(str(MODEL_PATH))

    with open(CLASS_INDICES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    combined_history = {
        "accuracy": [float(v) for v in history.history.get("accuracy", [])],
        "val_accuracy": [float(v) for v in history.history.get("val_accuracy", [])],
        "loss": [float(v) for v in history.history.get("loss", [])],
        "val_loss": [float(v) for v in history.history.get("val_loss", [])],
    }

    metrics_payload = {
        "architecture": "MobileNetV2 Transfer Learning CNN",
        "preprocessing": "internal_rescaling",
        "dataset": dataset_label,
        "num_classes": num_classes,
        "class_names": class_names,
        "train_samples": int(len(train_y)),
        "val_samples": int(len(val_y)),
        "epochs_completed": len(combined_history["accuracy"]),
        "val_accuracy": round(float(val_acc), 4),
        "val_loss": round(float(val_loss), 4),
        "history": combined_history,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    with open(TRAINING_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    if source == "local":
        export_sample_test_images(dataset_dir, class_names)

    print(
        f"[Train] Complete! Model saved to {MODEL_PATH} | "
        f"Validation Accuracy: {val_acc * 100:.2f}% | Validation Loss: {val_loss:.4f}"
    )
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgroVision PlantVillage CNN model.")
    parser.add_argument(
        "--source",
        choices=["local", "tfds"],
        default="local",
        help="Dataset source: 'local' (data/plantvillage) or 'tfds' (tensorflow_datasets).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs on bottleneck features.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Optional cap per class when using --source tfds (0 = use full dataset).",
    )
    args = parser.parse_args()

    train_model(
        source=args.source,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
