"""Tests for Stage 3: Annotation QA validation engine."""

import json
from pathlib import Path

from PIL import Image

from src.annotation_validator import ValidationConfig, validate_dataset


def test_validator_catches_all_error_categories(tmp_path: Path):
    project_root = tmp_path
    img_dir = project_root / "dataset" / "images" / "Bottle"
    ann_dir = project_root / "dataset" / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    img_path = img_dir / "sample.jpg"
    Image.new("RGB", (200, 150), color=(100, 100, 100)).save(img_path)

    # 1. File with multiple box-level errors + wrong dimensions
    bad_ann = {
        "image_filename": "sample.jpg",
        "relative_path": "dataset/images/Bottle/sample.jpg",
        "image_width": 999,  # Wrong dimensions
        "image_height": 150,
        "annotations": [
            {"id": 1, "label": "", "bbox": [10, 10, 60, 60]},              # Missing label
            {"id": 2, "label": "Spaceship", "bbox": [10, 10, 60, 60]},     # Invalid category
            {"id": 3, "label": "Bottle", "bbox": [-5, 10, 50, 50]},        # Negative coords
            {"id": 4, "label": "Bottle", "bbox": [150, 10, 240, 50]},      # Out of bounds
            {"id": 5, "label": "Bottle", "bbox": [30, 30, 30, 80]},        # Zero-area
            {"id": 6, "label": "Bottle", "bbox": [10, 10, 14, 14]},        # Extremely small
            {"id": 7, "label": "Bottle", "bbox": [20, 20, 80, 90]},        # Valid
            {"id": 8, "label": "Bottle", "bbox": [20, 20, 80, 90]},        # Duplicate of #7
        ],
    }
    (ann_dir / "bad.json").write_text(json.dumps(bad_ann), encoding="utf-8")

    # 2. Missing image file
    missing_img_ann = {
        "image_filename": "gone.jpg",
        "relative_path": "dataset/images/Bottle/gone.jpg",
        "image_width": 100,
        "image_height": 100,
        "annotations": [],
    }
    (ann_dir / "missing.json").write_text(json.dumps(missing_img_ann), encoding="utf-8")

    # 3. Corrupted JSON format
    (ann_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")

    report = validate_dataset(
        annotations_dir=ann_dir,
        valid_categories=["Bottle", "Cup"],
        config=ValidationConfig(),
        project_root=project_root,
    )

    err_types = set(report.error_type_counts.keys())
    expected_errors = {
        "Incorrect Image Dimensions",
        "Missing Label",
        "Invalid Category Name",
        "Negative Coordinates",
        "Out of Image Boundaries",
        "Zero-Area Bounding Box",
        "Extremely Small Bounding Box",
        "Duplicate Annotation",
        "Missing Image File",
        "Invalid Annotation Format",
    }
    assert expected_errors.issubset(err_types)
    assert report.total_annotations == 8
    assert report.valid_annotations == 1
    assert report.invalid_annotations == 7
    assert round(report.validation_pass_percentage, 2) == 12.5
