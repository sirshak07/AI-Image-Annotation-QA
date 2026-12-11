"""Tests for Stage 4: OpenCV-based image quality assessment."""

from pathlib import Path

import cv2
import numpy as np

from src.image_quality import QualityThresholds, analyze_image_quality


def test_image_quality_flags(tmp_path: Path):
    thresholds = QualityThresholds(
        min_brightness=45.0,
        max_brightness=215.0,
        min_sharpness_laplacian=80.0,
        min_width=320,
        min_height=240,
        min_contrast_std=25.0,
    )

    # 1. Dark + low contrast + blurry (uniform near-black)
    dark_path = tmp_path / "dark.png"
    cv2.imwrite(str(dark_path), np.full((300, 400, 3), 15, dtype=np.uint8))
    dark_res = analyze_image_quality(dark_path, thresholds=thresholds, project_root=tmp_path)
    assert dark_res.is_too_dark
    assert dark_res.is_low_contrast
    assert dark_res.is_blurry

    # 2. Too bright (uniform near-white)
    bright_path = tmp_path / "bright.png"
    cv2.imwrite(str(bright_path), np.full((300, 400, 3), 245, dtype=np.uint8))
    bright_res = analyze_image_quality(bright_path, thresholds=thresholds, project_root=tmp_path)
    assert bright_res.is_too_bright

    # 3. Low resolution
    low_res_path = tmp_path / "small.png"
    cv2.imwrite(str(low_res_path), np.full((100, 100, 3), 128, dtype=np.uint8))
    small_res = analyze_image_quality(low_res_path, thresholds=thresholds, project_root=tmp_path)
    assert small_res.is_low_resolution

    # 4. Crisp high-contrast checkerboard (should pass all checks)
    sharp_path = tmp_path / "sharp.png"
    grid = np.indices((300, 400)).sum(axis=0) // 10
    checker = ((grid % 2) * 200 + 25).astype(np.uint8)
    cv2.imwrite(str(sharp_path), cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR))
    sharp_res = analyze_image_quality(sharp_path, thresholds=thresholds, project_root=tmp_path)
    assert sharp_res.quality_status == "Pass"
    assert sharp_res.flags == []
