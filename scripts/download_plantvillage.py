"""
Download real PlantVillage color leaf images from the official spMohanty/PlantVillage-Dataset repository.
Uses urllib.request with thread-pool concurrency (IPv4-safe).

Usage:
    python scripts/download_plantvillage.py --max-per-class 50
    python scripts/download_plantvillage.py --max-per-class 0   # Download entire raw/color dataset
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATASET_DIR, SAMPLE_IMAGES_DIR

TREE_API_URL = "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/git/trees/master?recursive=1"
RAW_BASE_URL = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/"


def fetch_color_image_paths() -> Dict[str, List[str]]:
    """Fetch all image paths under raw/color/ using a single GitHub recursive tree request."""
    req = urllib.request.Request(
        TREE_API_URL,
        headers={"User-Agent": "AgroVision-PlantVillage-Downloader"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    by_class: Dict[str, List[str]] = defaultdict(list)
    for node in payload.get("tree", []):
        path = node.get("path", "")
        if not path.startswith("raw/color/") or node.get("type") != "blob":
            continue
        parts = path.split("/")
        if len(parts) != 4:
            continue
        cls_name = parts[2]
        if parts[3].lower().endswith((".jpg", ".jpeg", ".png")):
            by_class[cls_name].append(path)

    for cls_name in by_class:
        by_class[cls_name].sort()
    return dict(sorted(by_class.items()))


def _download_one(task: Tuple[str, Path]) -> bool:
    rel_path, dest_path = task
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    encoded_path = "/".join(urllib.parse.quote(seg) for seg in rel_path.split("/"))
    url = RAW_BASE_URL + encoded_path
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "AgroVision-PlantVillage-Downloader"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        if data:
            dest_path.write_bytes(data)
            return True
    except Exception:
        return False
    return False


def download_plantvillage(max_per_class: int = 50, workers: int = 16) -> None:
    print("[Dataset] Fetching PlantVillage file tree from GitHub...")
    by_class = fetch_color_image_paths()
    print(f"[Dataset] Found {len(by_class)} classes.")

    tasks: List[Tuple[str, Path]] = []
    sample_tasks: List[Tuple[str, Path]] = []

    preferred_samples = {
        "Apple___Apple_scab",
        "Apple___healthy",
        "Corn_(maize)___Common_rust_",
        "Grape___Black_rot",
        "Potato___Early_blight",
        "Potato___healthy",
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___healthy",
    }

    for cls_name, paths in by_class.items():
        subset = paths[:max_per_class] if max_per_class > 0 else paths
        for rel in subset:
            fname = Path(rel).name
            tasks.append((rel, DATASET_DIR / cls_name / fname))
        if cls_name in preferred_samples and len(paths) > (max_per_class + 1 if max_per_class > 0 else 1):
            sample_rel = paths[-1]
            ext = Path(sample_rel).suffix.lower() or ".jpg"
            sample_tasks.append((sample_rel, SAMPLE_IMAGES_DIR / f"{cls_name}{ext}"))

    all_tasks = tasks + sample_tasks
    print(f"[Dataset] Downloading {len(tasks)} training/val images + {len(sample_tasks)} held-out samples...")

    ok_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for ok in pool.map(_download_one, all_tasks):
            if ok:
                ok_count += 1

    print(f"[Dataset] Done! Successfully downloaded {ok_count}/{len(all_tasks)} images into {DATASET_DIR}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PlantVillage color leaf dataset.")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=50,
        help="Number of images per class to download (0 = all 54,303 images).",
    )
    parser.add_argument("--workers", type=int, default=16, help="Concurrent download threads.")
    args = parser.parse_args()
    download_plantvillage(max_per_class=args.max_per_class, workers=args.workers)


if __name__ == "__main__":
    main()
