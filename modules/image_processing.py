"""
OpenCV image validation, preprocessing, HSV color segmentation, and feature extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from config import IMAGE_SIZE


@dataclass
class ProcessedLeafResult:
    """Container for all intermediate OpenCV visual stages and extracted numeric features."""

    original_rgb: np.ndarray
    resized_rgb: np.ndarray
    denoised_rgb: np.ndarray
    hsv_image: np.ndarray
    hue_channel_vis: np.ndarray
    sat_channel_vis: np.ndarray
    val_channel_vis: np.ndarray
    healthy_mask: np.ndarray
    lesion_mask: np.ndarray
    segmented_healthy_rgb: np.ndarray
    segmented_lesion_rgb: np.ndarray
    contour_overlay_rgb: np.ndarray
    edge_map_rgb: np.ndarray
    features: Dict[str, Any]


def decode_and_validate_image(file_bytes: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Decode raw uploaded/captured image bytes using OpenCV, apply EXIF orientation for mobile photos,
    bound oversized photos to <=1024px for fast CPU/memory processing, and validate dimensions.
    Returns (rgb_image, metadata_dict). Raises ValueError on invalid input.
    """
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    # Apply EXIF orientation reliably for all mobile JPEG/WebP photos (ICC/XMP headers can push Exif > 4KB)
    rgb: np.ndarray | None = None
    orig_w = 0
    orig_h = 0
    channels = 3
    if file_bytes[:2] == b"\xff\xd8" or (file_bytes[:4] == b"RIFF" and file_bytes[8:12] == b"WEBP"):
        try:
            import io
            from PIL import Image, ImageOps

            with Image.open(io.BytesIO(file_bytes)) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img)
                if pil_img.mode != "RGB":
                    pil_img = pil_img.convert("RGB")
                orig_w, orig_h = pil_img.size
                rgb = np.asarray(pil_img, dtype=np.uint8)
        except Exception:
            rgb = None

    if rgb is None:
        np_arr = np.frombuffer(file_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError(
                "Unable to decode image. Please upload a valid JPG, PNG, BMP, or WEBP image."
            )
        orig_h, orig_w, channels = bgr.shape
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if orig_h < 32 or orig_w < 32:
        raise ValueError(
            f"Image resolution ({orig_w}x{orig_h}) is too small. Minimum required is 32x32 pixels."
        )

    # Bound huge 12MP+ phone photos to max 1024px side so OpenCV + Streamlit session state stay lightweight
    max_dim = max(orig_h, orig_w)
    if max_dim > 1024:
        scale = 1024.0 / float(max_dim)
        new_w = max(32, int(round(orig_w * scale)))
        new_h = max(32, int(round(orig_h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    meta = {
        "original_width": int(orig_w),
        "original_height": int(orig_h),
        "channels": int(channels),
        "aspect_ratio": round(orig_w / orig_h, 3),
    }
    return rgb, meta


def process_leaf_image(
    rgb_image: np.ndarray,
    blur_kernel: int = 5,
    bilateral_d: int = 7,
    hue_green_low: int = 28,
    hue_green_high: int = 95,
    lesion_sat_min: int = 35,
) -> ProcessedLeafResult:
    """
    Execute the complete OpenCV plant leaf analysis pipeline:
      1. Resize to standard CNN input (224x224) + display copy
      2. Noise removal (Gaussian blur + Bilateral filtering)
      3. BGR/RGB -> HSV color space conversion
      4. HSV color segmentation (healthy green chlorophyll vs chlorotic/necrotic lesions)
      5. Morphological refinement, Canny edge detection, contour detection & feature extraction
    """
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    blur_kernel = max(3, min(15, blur_kernel))

    # 1. Resize
    resized_rgb = cv2.resize(rgb_image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    # 2. Noise Removal (Gaussian + Bilateral edge-preserving filter)
    gaussian_rgb = cv2.GaussianBlur(resized_rgb, (blur_kernel, blur_kernel), 0)
    denoised_rgb = cv2.bilateralFilter(gaussian_rgb, d=bilateral_d, sigmaColor=55, sigmaSpace=55)

    # 3. Color Space Conversion (RGB -> HSV)
    hsv = cv2.cvtColor(denoised_rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # Create readable visual maps for H, S, V channels
    hue_vis = cv2.cvtColor(cv2.applyColorMap(h_ch, cv2.COLORMAP_HSV), cv2.COLOR_BGR2RGB)
    sat_vis = cv2.cvtColor(cv2.applyColorMap(s_ch, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    val_vis = cv2.cvtColor(v_ch, cv2.COLOR_GRAY2RGB)

    # 4. Foreground Leaf Extraction & Color Segmentation
    # Exclude very bright uniform white/gray backgrounds or near-black shadows
    leaf_foreground = (s_ch >= 20) & (v_ch >= 25) & ~((s_ch < 25) & (v_ch > 215))
    leaf_mask_u8 = (leaf_foreground.astype(np.uint8)) * 255

    # If background filtering removes almost everything (e.g. pale leaf), fall back to full frame
    if int(np.count_nonzero(leaf_mask_u8)) < 0.05 * leaf_mask_u8.size:
        leaf_mask_u8 = np.full(h_ch.shape, 255, dtype=np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    leaf_mask_u8 = cv2.morphologyEx(leaf_mask_u8, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Healthy chlorophyll green mask in OpenCV HSV (H: 0..179)
    healthy_raw = cv2.inRange(
        hsv,
        np.array([hue_green_low, 30, 25], dtype=np.uint8),
        np.array([hue_green_high, 255, 255], dtype=np.uint8),
    )
    healthy_mask = cv2.bitwise_and(healthy_raw, leaf_mask_u8)
    healthy_mask = cv2.morphologyEx(healthy_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Diseased / chlorotic / necrotic tissue mask:
    # Yellow/orange/brown/rust hues (H: 5..hue_green_low-1) OR dark necrotic spots within leaf
    yellow_brown_mask = cv2.inRange(
        hsv,
        np.array([4, lesion_sat_min, 25], dtype=np.uint8),
        np.array([max(5, hue_green_low - 1), 255, 255], dtype=np.uint8),
    )
    dark_necrotic_mask = cv2.inRange(
        hsv,
        np.array([0, 15, 20], dtype=np.uint8),
        np.array([179, 255, 85], dtype=np.uint8),
    )
    lesion_raw = cv2.bitwise_or(yellow_brown_mask, dark_necrotic_mask)
    lesion_mask = cv2.bitwise_and(lesion_raw, leaf_mask_u8)
    lesion_mask = cv2.bitwise_and(lesion_mask, cv2.bitwise_not(healthy_mask))
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Segmented visual outputs
    segmented_healthy_rgb = cv2.bitwise_and(denoised_rgb, denoised_rgb, mask=healthy_mask)
    segmented_lesion_rgb = cv2.bitwise_and(denoised_rgb, denoised_rgb, mask=lesion_mask)

    # 5. Contours & Edge Detection for Lesion Localization & Texture Metrics
    contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    significant_contours = [c for c in contours if cv2.contourArea(c) >= 18.0]

    contour_overlay_rgb = denoised_rgb.copy()
    # Tint healthy mask subtly green and lesion contours bright crimson/amber
    lesion_tint = np.zeros_like(contour_overlay_rgb)
    lesion_tint[lesion_mask > 0] = [239, 68, 68]
    contour_overlay_rgb = cv2.addWeighted(contour_overlay_rgb, 0.82, lesion_tint, 0.38, 0)
    cv2.drawContours(contour_overlay_rgb, significant_contours, -1, (255, 214, 10), 1)
    for cnt in significant_contours[:15]:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(contour_overlay_rgb, (x, y), (x + w, y + h), (220, 38, 38), 1)

    gray = cv2.cvtColor(denoised_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, threshold1=60, threshold2=150)
    edge_map_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

    # Quantitative Feature Extraction
    leaf_pixels = max(1, int(np.count_nonzero(leaf_mask_u8)))
    healthy_pixels = int(np.count_nonzero(healthy_mask))
    lesion_pixels = int(np.count_nonzero(lesion_mask))

    healthy_green_pct = round((healthy_pixels / leaf_pixels) * 100.0, 2)
    lesion_pct = round((lesion_pixels / leaf_pixels) * 100.0, 2)

    # Color & texture statistics within leaf foreground
    fg_bool = leaf_mask_u8 > 0
    mean_rgb = [round(float(np.mean(resized_rgb[:, :, i][fg_bool])), 2) for i in range(3)]
    std_rgb = [round(float(np.std(resized_rgb[:, :, i][fg_bool])), 2) for i in range(3)]
    mean_hsv = [
        round(float(np.mean(h_ch[fg_bool])), 2),
        round(float(np.mean(s_ch[fg_bool])), 2),
        round(float(np.mean(v_ch[fg_bool])), 2),
    ]

    edge_density_pct = round((float(np.count_nonzero(edges)) / float(edges.size)) * 100.0, 2)
    laplacian_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)

    # Greenness Index (Excess Green: 2G - R - B normalized)
    r_f, g_f, b_f = mean_rgb[0], mean_rgb[1], mean_rgb[2]
    excess_green = round((2 * g_f - r_f - b_f) / 255.0, 4)

    features = {
        "image_width": IMAGE_SIZE[0],
        "image_height": IMAGE_SIZE[1],
        "leaf_coverage_pct": round((leaf_pixels / float(leaf_mask_u8.size)) * 100.0, 2),
        "healthy_green_pct": healthy_green_pct,
        "lesion_pct": lesion_pct,
        "lesion_region_count": len(significant_contours),
        "mean_rgb": {"R": mean_rgb[0], "G": mean_rgb[1], "B": mean_rgb[2]},
        "std_rgb": {"R": std_rgb[0], "G": std_rgb[1], "B": std_rgb[2]},
        "mean_hsv": {"H": mean_hsv[0], "S": mean_hsv[1], "V": mean_hsv[2]},
        "excess_green_index": excess_green,
        "edge_density_pct": edge_density_pct,
        "texture_sharpness": laplacian_var,
    }

    return ProcessedLeafResult(
        original_rgb=rgb_image,
        resized_rgb=resized_rgb,
        denoised_rgb=denoised_rgb,
        hsv_image=hsv,
        hue_channel_vis=hue_vis,
        sat_channel_vis=sat_vis,
        val_channel_vis=val_vis,
        healthy_mask=healthy_mask,
        lesion_mask=lesion_mask,
        segmented_healthy_rgb=segmented_healthy_rgb,
        segmented_lesion_rgb=segmented_lesion_rgb,
        contour_overlay_rgb=contour_overlay_rgb,
        edge_map_rgb=edge_map_rgb,
        features=features,
    )
