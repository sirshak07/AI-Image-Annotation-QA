"""OpenCV-based image quality assessment module.

Computes interpretable computer-vision metrics for each image:
- Mean pixel intensity (average brightness)
- Brightness standard deviation (RMS contrast / intensity spread)
- Dynamic range (5th-to-95th percentile grayscale spread)
- Laplacian variance (edge sharpness / blur estimation)
- Image resolution (width, height, megapixels)

All thresholds are configurable via `QualityThresholds`. See module docstrings
and `THRESHOLD_LIMITATIONS` for caveats on automated heuristics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from src.config import IMAGES_DIR, PROJECT_ROOT, SUPPORTED_IMAGE_EXTENSIONS


THRESHOLD_LIMITATIONS = """
### Limitations of Heuristic Image Quality Thresholds
1. **Laplacian Variance (Blur Detection):** Measures high-frequency edge energy. Images with smooth,
   minimalist backgrounds (e.g., a product on a plain white table) naturally exhibit lower Laplacian
   variance than cluttered textured scenes, even when the subject is in sharp focus. Conversely,
   sensor noise or JPEG compression artifacts can artificially inflate Laplacian variance.
2. **Mean Pixel Intensity (Brightness):** Global averaging cannot distinguish between an
   underexposed subject and an intentional dark background, or between an overexposed shot and a
   clean white studio background.
3. **Standard Deviation & Dynamic Range (Contrast):** Low standard deviation flags flat, hazy,
   or washed-out images, yet a large uniform background can dominate the global histogram even when
   the foreground object itself has crisp local contrast.
4. **Resolution Thresholds:** High pixel dimensions do not guarantee high optical detail if an
   image has been upscaled from a low-resolution thumbnail.

Treat these flags as **triage signals for human review**, not automatic deletion rules.
""".strip()


@dataclass
class QualityThresholds:
    """Configurable thresholds for flagging potential image quality issues."""

    min_brightness: float = 45.0
    max_brightness: float = 215.0
    min_sharpness_laplacian: float = 80.0
    min_width: int = 320
    min_height: int = 240
    min_contrast_std: float = 25.0


@dataclass
class ImageQualityResult:
    """Quality metrics and diagnostic flags for a single image."""

    filename: str
    relative_path: str
    category: str
    width: int
    height: int
    megapixels: float
    mean_brightness: float
    brightness_std: float
    dynamic_range_p95_p5: float
    laplacian_variance: float
    is_too_dark: bool = False
    is_too_bright: bool = False
    is_blurry: bool = False
    is_low_resolution: bool = False
    is_low_contrast: bool = False
    flags: List[str] = field(default_factory=list)
    quality_status: str = "Pass"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["flags"] = ", ".join(self.flags) if self.flags else "None"
        return data


def _imread_unicode_safe(image_path: Path) -> Optional[np.ndarray]:
    """Read an image with OpenCV safely on Windows even if the path contains Unicode."""
    try:
        raw = np.fromfile(str(image_path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except OSError:
        return None


def analyze_image_quality(
    image_path: Path,
    thresholds: Optional[QualityThresholds] = None,
    project_root: Path = PROJECT_ROOT,
) -> ImageQualityResult:
    """Analyze a single image using OpenCV and flag potential quality issues."""
    cfg = thresholds or QualityThresholds()
    bgr = _imread_unicode_safe(image_path)
    if bgr is None:
        raise ValueError(f"OpenCV could not decode image: {image_path}")

    height, width = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    mean_brightness = float(np.mean(gray))
    brightness_std = float(np.std(gray))
    p5, p95 = np.percentile(gray, [5, 95])
    dynamic_range = float(p95 - p5)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    megapixels = round((width * height) / 1_000_000.0, 3)

    is_too_dark = mean_brightness < cfg.min_brightness
    is_too_bright = mean_brightness > cfg.max_brightness
    is_blurry = laplacian_var < cfg.min_sharpness_laplacian
    is_low_res = width < cfg.min_width or height < cfg.min_height
    is_low_contrast = brightness_std < cfg.min_contrast_std

    flags: List[str] = []
    if is_too_dark:
        flags.append("Too Dark")
    if is_too_bright:
        flags.append("Too Bright")
    if is_blurry:
        flags.append("Blurry")
    if is_low_res:
        flags.append("Low Resolution")
    if is_low_contrast:
        flags.append("Low Contrast")

    try:
        rel_path = image_path.relative_to(project_root).as_posix()
    except ValueError:
        rel_path = image_path.as_posix()

    category = image_path.parent.name if image_path.parent != IMAGES_DIR else "Uncategorized"

    return ImageQualityResult(
        filename=image_path.name,
        relative_path=rel_path,
        category=category,
        width=width,
        height=height,
        megapixels=megapixels,
        mean_brightness=round(mean_brightness, 2),
        brightness_std=round(brightness_std, 2),
        dynamic_range_p95_p5=round(dynamic_range, 2),
        laplacian_variance=round(laplacian_var, 2),
        is_too_dark=is_too_dark,
        is_too_bright=is_too_bright,
        is_blurry=is_blurry,
        is_low_resolution=is_low_res,
        is_low_contrast=is_low_contrast,
        flags=flags,
        quality_status="Flagged" if flags else "Pass",
    )


def analyze_dataset_quality(
    images_dir: Path = IMAGES_DIR,
    thresholds: Optional[QualityThresholds] = None,
    project_root: Path = PROJECT_ROOT,
) -> Tuple[List[ImageQualityResult], pd.DataFrame, Dict[str, Any]]:
    """Run OpenCV quality analysis across all images in `dataset/images/`."""
    results: List[ImageQualityResult] = []
    if images_dir.exists():
        for img_path in sorted(images_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            try:
                results.append(
                    analyze_image_quality(
                        img_path,
                        thresholds=thresholds,
                        project_root=project_root,
                    )
                )
            except ValueError:
                continue

    df = pd.DataFrame([r.to_dict() for r in results])
    total = len(results)
    flagged = sum(1 for r in results if r.flags)
    summary = {
        "total_analyzed": total,
        "passed_count": total - flagged,
        "flagged_count": flagged,
        "too_dark_count": sum(1 for r in results if r.is_too_dark),
        "too_bright_count": sum(1 for r in results if r.is_too_bright),
        "blurry_count": sum(1 for r in results if r.is_blurry),
        "low_resolution_count": sum(1 for r in results if r.is_low_resolution),
        "low_contrast_count": sum(1 for r in results if r.is_low_contrast),
    }
    return results, df, summary
