"""Python-based annotation validation engine for bounding-box quality assurance.

Checks annotation JSON files against strict structural, geometric, semantic,
and filesystem integrity rules, returning both per-error diagnostics and
dataset-wide summary metrics.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, UnidentifiedImageError

from src.config import ANNOTATIONS_DIR, PROJECT_ROOT, load_categories


@dataclass
class ValidationConfig:
    """Configurable thresholds for annotation validation."""

    min_box_width_px: float = 10.0
    min_box_height_px: float = 10.0
    min_box_area_px: float = 100.0
    duplicate_iou_threshold: float = 0.95


@dataclass
class ValidationIssue:
    """Represents one detected annotation or file-level QA error."""

    annotation_file: str
    relative_image_path: str
    box_index: Optional[int]  # 0-based index into annotations[], or None for file-level errors
    error_type: str
    message: str
    severity: str = "error"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    """Dataset-wide quality assurance validation summary."""

    total_images: int = 0
    total_annotations: int = 0
    valid_annotations: int = 0
    invalid_annotations: int = 0
    file_level_errors: int = 0
    validation_pass_percentage: float = 100.0
    error_type_counts: Dict[str, int] = field(default_factory=dict)
    issues: List[ValidationIssue] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_images": self.total_images,
            "total_annotations": self.total_annotations,
            "valid_annotations": self.valid_annotations,
            "invalid_annotations": self.invalid_annotations,
            "file_level_errors": self.file_level_errors,
            "validation_pass_percentage": round(self.validation_pass_percentage, 2),
            "error_type_counts": dict(self.error_type_counts),
            "issues": [issue.to_dict() for issue in self.issues],
        }


def compute_box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def _resolve_image_path(rel_path: str, project_root: Path = PROJECT_ROOT) -> Path:
    p = Path(rel_path)
    return p if p.is_absolute() else (project_root / p)


def validate_single_annotation_file(
    ann_path: Path,
    valid_categories: Optional[List[str]] = None,
    config: Optional[ValidationConfig] = None,
    project_root: Path = PROJECT_ROOT,
) -> Tuple[int, int, List[ValidationIssue]]:
    """Validate one annotation JSON file.

    Returns `(num_annotations, num_invalid_annotations, issues)`.
    """
    cfg = config or ValidationConfig()
    categories = valid_categories if valid_categories is not None else load_categories()
    valid_cat_set = {c.strip() for c in categories}
    issues: List[ValidationIssue] = []

    try:
        raw_text = ann_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(
            ValidationIssue(
                annotation_file=ann_path.name,
                relative_image_path="",
                box_index=None,
                error_type="Invalid Annotation Format",
                message=f"Could not parse annotation JSON: {exc}",
            )
        )
        return 0, 0, issues

    if not isinstance(data, dict):
        issues.append(
            ValidationIssue(
                annotation_file=ann_path.name,
                relative_image_path="",
                box_index=None,
                error_type="Invalid Annotation Format",
                message="Annotation root JSON must be an object.",
            )
        )
        return 0, 0, issues

    rel_img = str(data.get("relative_path", "")).strip()
    if not rel_img:
        issues.append(
            ValidationIssue(
                annotation_file=ann_path.name,
                relative_image_path="",
                box_index=None,
                error_type="Invalid Annotation Format",
                message="Missing 'relative_path' field in annotation JSON.",
            )
        )
        return 0, 0, issues

    annotations = data.get("annotations")
    if not isinstance(annotations, list):
        issues.append(
            ValidationIssue(
                annotation_file=ann_path.name,
                relative_image_path=rel_img,
                box_index=None,
                error_type="Invalid Annotation Format",
                message="'annotations' field must be a list.",
            )
        )
        return 0, 0, issues

    # Check image existence and actual dimensions
    img_path = _resolve_image_path(rel_img, project_root=project_root)
    actual_width: Optional[int] = None
    actual_height: Optional[int] = None

    if not img_path.exists():
        issues.append(
            ValidationIssue(
                annotation_file=ann_path.name,
                relative_image_path=rel_img,
                box_index=None,
                error_type="Missing Image File",
                message=f"Image file not found at '{rel_img}'.",
            )
        )
    else:
        try:
            with Image.open(img_path) as img:
                actual_width, actual_height = img.width, img.height
        except (UnidentifiedImageError, OSError) as exc:
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=None,
                    error_type="Missing Image File",
                    message=f"Image file is unreadable: {exc}",
                )
            )

    recorded_w = data.get("image_width")
    recorded_h = data.get("image_height")
    if actual_width is not None and actual_height is not None:
        if not isinstance(recorded_w, (int, float)) or not isinstance(recorded_h, (int, float)):
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=None,
                    error_type="Incorrect Image Dimensions",
                    message=f"Missing/invalid image_width or image_height (actual {actual_width}x{actual_height}).",
                )
            )
        elif int(recorded_w) != actual_width or int(recorded_h) != actual_height:
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=None,
                    error_type="Incorrect Image Dimensions",
                    message=(
                        f"Recorded dimensions ({int(recorded_w)}x{int(recorded_h)}) do not match "
                        f"actual image dimensions ({actual_width}x{actual_height})."
                    ),
                )
            )

    bound_w = actual_width if actual_width is not None else (int(recorded_w) if isinstance(recorded_w, (int, float)) else None)
    bound_h = actual_height if actual_height is not None else (int(recorded_h) if isinstance(recorded_h, (int, float)) else None)

    invalid_box_indices = set()
    parsed_valid_boxes: List[Tuple[int, str, List[float]]] = []

    for idx, box in enumerate(annotations):
        if not isinstance(box, dict):
            invalid_box_indices.add(idx)
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=idx,
                    error_type="Invalid Annotation Format",
                    message=f"Box #{idx + 1} must be a JSON object.",
                )
            )
            continue

        # 1. Label checks
        label = box.get("label")
        if not isinstance(label, str) or not label.strip():
            invalid_box_indices.add(idx)
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=idx,
                    error_type="Missing Label",
                    message=f"Box #{idx + 1} is missing a category label.",
                )
            )
        elif label.strip() not in valid_cat_set:
            invalid_box_indices.add(idx)
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=idx,
                    error_type="Invalid Category Name",
                    message=f"Box #{idx + 1} uses unknown category '{label}'.",
                )
            )

        # 2. Coordinate format check
        bbox = box.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            invalid_box_indices.add(idx)
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=idx,
                    error_type="Invalid Annotation Format",
                    message=f"Box #{idx + 1} 'bbox' must be a list of 4 numbers [x1, y1, x2, y2].",
                )
            )
            continue

        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except (TypeError, ValueError):
            invalid_box_indices.add(idx)
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=idx,
                    error_type="Invalid Annotation Format",
                    message=f"Box #{idx + 1} contains non-numeric coordinates: {bbox}.",
                )
            )
            continue

        # 3. Negative coordinates
        if x1 < 0 or y1 < 0 or x2 < 0 or y2 < 0:
            invalid_box_indices.add(idx)
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=idx,
                    error_type="Negative Coordinates",
                    message=f"Box #{idx + 1} has negative coordinates {[x1, y1, x2, y2]}.",
                )
            )

        # 4. Out-of-bounds check
        if bound_w is not None and bound_h is not None:
            if x1 > bound_w or x2 > bound_w or y1 > bound_h or y2 > bound_h:
                invalid_box_indices.add(idx)
                issues.append(
                    ValidationIssue(
                        annotation_file=ann_path.name,
                        relative_image_path=rel_img,
                        box_index=idx,
                        error_type="Out of Image Boundaries",
                        message=(
                            f"Box #{idx + 1} {[x1, y1, x2, y2]} exceeds image bounds "
                            f"({bound_w}x{bound_h})."
                        ),
                    )
                )

        # 5. Zero-area / inverted bounding boxes
        width = x2 - x1
        height = y2 - y1
        area = width * height
        if width <= 0 or height <= 0:
            invalid_box_indices.add(idx)
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=idx,
                    error_type="Zero-Area Bounding Box",
                    message=f"Box #{idx + 1} has zero or negative width/height ({width:.1f}x{height:.1f}).",
                )
            )
            continue

        # 6. Extremely small bounding boxes
        if width < cfg.min_box_width_px or height < cfg.min_box_height_px or area < cfg.min_box_area_px:
            invalid_box_indices.add(idx)
            issues.append(
                ValidationIssue(
                    annotation_file=ann_path.name,
                    relative_image_path=rel_img,
                    box_index=idx,
                    error_type="Extremely Small Bounding Box",
                    message=(
                        f"Box #{idx + 1} is too small ({width:.1f}x{height:.1f} px, area={area:.1f} px^2). "
                        f"Minimum required: {cfg.min_box_width_px}x{cfg.min_box_height_px} px."
                    ),
                )
            )

        # 7. Duplicate annotation check against prior valid boxes in the same image
        clean_label = label.strip() if isinstance(label, str) else ""
        for prev_idx, prev_label, prev_bbox in parsed_valid_boxes:
            if clean_label and prev_label == clean_label:
                iou = compute_box_iou([x1, y1, x2, y2], prev_bbox)
                if iou >= cfg.duplicate_iou_threshold:
                    invalid_box_indices.add(idx)
                    issues.append(
                        ValidationIssue(
                            annotation_file=ann_path.name,
                            relative_image_path=rel_img,
                            box_index=idx,
                            error_type="Duplicate Annotation",
                            message=(
                                f"Box #{idx + 1} duplicates Box #{prev_idx + 1} "
                                f"(label='{clean_label}', IoU={iou:.3f})."
                            ),
                        )
                    )
                    break

        parsed_valid_boxes.append((idx, clean_label, [x1, y1, x2, y2]))

    return len(annotations), len(invalid_box_indices), issues


def validate_dataset(
    annotations_dir: Path = ANNOTATIONS_DIR,
    valid_categories: Optional[List[str]] = None,
    config: Optional[ValidationConfig] = None,
    project_root: Path = PROJECT_ROOT,
) -> ValidationReport:
    """Validate all annotation files in `dataset/annotations/` and build a QA report."""
    report = ValidationReport()
    if not annotations_dir.exists():
        return report

    ann_files = sorted(annotations_dir.glob("*.json"))
    categories = valid_categories if valid_categories is not None else load_categories()
    cfg = config or ValidationConfig()

    error_counter: Counter[str] = Counter()

    for ann_path in ann_files:
        report.total_images += 1
        num_boxes, num_invalid_boxes, file_issues = validate_single_annotation_file(
            ann_path=ann_path,
            valid_categories=categories,
            config=cfg,
            project_root=project_root,
        )
        report.total_annotations += num_boxes
        report.invalid_annotations += num_invalid_boxes

        for issue in file_issues:
            error_counter[issue.error_type] += 1
            if issue.box_index is None:
                report.file_level_errors += 1
            report.issues.append(issue)

    report.valid_annotations = max(0, report.total_annotations - report.invalid_annotations)
    report.error_type_counts = dict(error_counter)

    if report.total_annotations > 0:
        report.validation_pass_percentage = (report.valid_annotations / report.total_annotations) * 100.0
    elif report.file_level_errors > 0:
        report.validation_pass_percentage = 0.0
    else:
        report.validation_pass_percentage = 100.0

    return report
