"""Dataset export and QA report generation module.

Supports exporting:
- COCO JSON (with full per-image licensing and creator attribution preserved)
- Flat CSV annotations merged with licensing metadata
- Annotated image previews (individually or bundled with a license manifest ZIP)
- Dataset metadata CSV
- Quality Assurance (validation + image quality + evaluation) reports in JSON and Markdown
"""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.annotation_evaluator import DatasetEvaluationReport
from src.annotation_tool import render_annotated_image
from src.annotation_validator import ValidationReport
from src.config import (
    ANNOTATIONS_DIR,
    METADATA_CSV_PATH,
    PROJECT_ROOT,
    REPORTS_DIR,
    load_categories,
)
from src.image_collector import load_metadata
from src.image_quality import ImageQualityResult


def _load_all_annotation_dicts(annotations_dir: Path = ANNOTATIONS_DIR) -> List[Dict[str, Any]]:
    """Read all valid annotation JSON dicts from disk."""
    if not annotations_dir.exists():
        return []
    items: List[Dict[str, Any]] = []
    for ann_file in sorted(annotations_dir.glob("*.json")):
        try:
            data = json.loads(ann_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "annotations" in data:
                items.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    return items


def _index_metadata_by_relpath(metadata_path: Path = METADATA_CSV_PATH) -> Dict[str, Dict[str, str]]:
    """Build lookup dictionaries keyed by relative_path and filename for license preservation."""
    df = load_metadata(metadata_path)
    by_rel: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        row_dict = {k: str(v) for k, v in row.to_dict().items()}
        rel = row_dict.get("relative_path", "").strip()
        fname = row_dict.get("filename", "").strip()
        if rel:
            by_rel[rel] = row_dict
        if fname and fname not in by_rel:
            by_rel[fname] = row_dict
    return by_rel


def export_coco_json(
    output_path: Optional[Path] = None,
    annotations_dir: Path = ANNOTATIONS_DIR,
    metadata_path: Path = METADATA_CSV_PATH,
    verified_only: bool = False,
) -> Dict[str, Any]:
    """Export annotations to COCO JSON format while preserving licensing and attribution."""
    ann_docs = _load_all_annotation_dicts(annotations_dir)
    if verified_only:
        ann_docs = [doc for doc in ann_docs if bool(doc.get("verified", False))]

    meta_index = _index_metadata_by_relpath(metadata_path)
    categories = load_categories()

    # Include any extra labels present in annotations
    seen_labels = list(categories)
    for doc in ann_docs:
        for box in doc.get("annotations", []):
            lbl = str(box.get("label", "")).strip()
            if lbl and lbl not in seen_labels:
                seen_labels.append(lbl)

    cat_id_map = {name: idx + 1 for idx, name in enumerate(seen_labels)}
    coco_categories = [{"id": cid, "name": name, "supercategory": "object"} for name, cid in cat_id_map.items()]

    license_id_map: Dict[str, int] = {}
    coco_licenses: List[Dict[str, Any]] = []

    def get_license_id(lic_name: str, lic_url: str) -> int:
        key = f"{lic_name}|{lic_url}"
        if key not in license_id_map:
            lid = len(coco_licenses) + 1
            license_id_map[key] = lid
            coco_licenses.append({"id": lid, "name": lic_name or "Unknown", "url": lic_url or ""})
        return license_id_map[key]

    coco_images: List[Dict[str, Any]] = []
    coco_annotations: List[Dict[str, Any]] = []
    ann_counter = 1

    for img_id, doc in enumerate(ann_docs, start=1):
        rel_path = str(doc.get("relative_path", "")).strip()
        fname = str(doc.get("image_filename") or Path(rel_path).name)
        meta = meta_index.get(rel_path) or meta_index.get(fname) or {}

        lic_name = meta.get("license_name", "Unspecified")
        lic_url = meta.get("license_url", "")
        lic_id = get_license_id(lic_name, lic_url)

        coco_images.append(
            {
                "id": img_id,
                "file_name": fname,
                "relative_path": rel_path,
                "width": int(doc.get("image_width", 0)),
                "height": int(doc.get("image_height", 0)),
                "license": lic_id,
                "license_name": lic_name,
                "license_url": lic_url,
                "creator": meta.get("creator", "Unknown"),
                "source_website": meta.get("source_website", "Unknown"),
                "original_url": meta.get("original_url", ""),
                "verified": bool(doc.get("verified", False)),
            }
        )

        for box in doc.get("annotations", []):
            bbox = box.get("bbox", [])
            label = str(box.get("label", "")).strip()
            if len(bbox) != 4 or label not in cat_id_map:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            coco_annotations.append(
                {
                    "id": ann_counter,
                    "image_id": img_id,
                    "category_id": cat_id_map[label],
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                }
            )
            ann_counter += 1

    coco_payload: Dict[str, Any] = {
        "info": {
            "description": "AI Image Annotation & Quality Assurance System Dataset",
            "version": "1.0",
            "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        },
        "licenses": coco_licenses,
        "categories": coco_categories,
        "images": coco_images,
        "annotations": coco_annotations,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")

    return coco_payload


def export_annotations_csv(
    output_path: Optional[Path] = None,
    annotations_dir: Path = ANNOTATIONS_DIR,
    metadata_path: Path = METADATA_CSV_PATH,
    verified_only: bool = False,
) -> pd.DataFrame:
    """Export flat bounding-box annotations joined with source & license metadata."""
    ann_docs = _load_all_annotation_dicts(annotations_dir)
    if verified_only:
        ann_docs = [doc for doc in ann_docs if bool(doc.get("verified", False))]

    meta_index = _index_metadata_by_relpath(metadata_path)
    rows: List[Dict[str, Any]] = []

    for doc in ann_docs:
        rel_path = str(doc.get("relative_path", "")).strip()
        fname = str(doc.get("image_filename") or Path(rel_path).name)
        meta = meta_index.get(rel_path) or meta_index.get(fname) or {}

        for box in doc.get("annotations", []):
            bbox = box.get("bbox", [])
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            rows.append(
                {
                    "image_filename": fname,
                    "relative_path": rel_path,
                    "image_width": int(doc.get("image_width", 0)),
                    "image_height": int(doc.get("image_height", 0)),
                    "status": doc.get("status", "annotated"),
                    "verified": bool(doc.get("verified", False)),
                    "box_id": box.get("id", ""),
                    "label": box.get("label", ""),
                    "x_min": round(x1, 2),
                    "y_min": round(y1, 2),
                    "x_max": round(x2, 2),
                    "y_max": round(y2, 2),
                    "box_width": round(w, 2),
                    "box_height": round(h, 2),
                    "area": round(w * h, 2),
                    "source_website": meta.get("source_website", ""),
                    "creator": meta.get("creator", ""),
                    "license_name": meta.get("license_name", ""),
                    "license_url": meta.get("license_url", ""),
                    "original_url": meta.get("original_url", ""),
                }
            )

    df = pd.DataFrame(rows)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8")
    return df


def export_annotated_previews(
    output_dir: Optional[Path] = None,
    annotations_dir: Path = ANNOTATIONS_DIR,
    metadata_path: Path = METADATA_CSV_PATH,
    project_root: Path = PROJECT_ROOT,
) -> Tuple[List[Path], bytes]:
    """Render annotated preview images to disk and return `(saved_paths, zip_bytes)`.

    The generated ZIP archive always includes `LICENSE_AND_ATTRIBUTION.csv` so
    exported previews retain full creator and license attribution.
    """
    target_dir = output_dir or (REPORTS_DIR / "annotated_previews")
    target_dir.mkdir(parents=True, exist_ok=True)

    ann_docs = _load_all_annotation_dicts(annotations_dir)
    categories = load_categories()
    meta_df = load_metadata(metadata_path)

    saved_paths: List[Path] = []
    zip_buffer = BytesIO()

    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for doc in ann_docs:
            boxes = doc.get("annotations", [])
            if not boxes:
                continue
            rel_path = str(doc.get("relative_path", "")).strip()
            if not rel_path:
                continue
            img_path = Path(rel_path) if Path(rel_path).is_absolute() else (project_root / rel_path)
            if not img_path.exists():
                continue

            rendered = render_annotated_image(img_path, boxes, categories=categories)
            preview_name = f"preview_{img_path.parent.name}_{img_path.stem}.jpg"
            out_file = target_dir / preview_name
            rendered.save(out_file, format="JPEG", quality=90)
            saved_paths.append(out_file)

            img_bytes = BytesIO()
            rendered.save(img_bytes, format="JPEG", quality=90)
            zf.writestr(f"previews/{preview_name}", img_bytes.getvalue())

        # Always include license & attribution manifest inside the ZIP
        zf.writestr("LICENSE_AND_ATTRIBUTION.csv", meta_df.to_csv(index=False).encode("utf-8"))

    return saved_paths, zip_buffer.getvalue()


def generate_qa_markdown_report(
    validation_report: Optional[ValidationReport] = None,
    quality_results: Optional[List[ImageQualityResult]] = None,
    evaluation_report: Optional[DatasetEvaluationReport] = None,
    output_path: Optional[Path] = None,
) -> str:
    """Build a readable Markdown Quality Assurance report combining all QA stages."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: List[str] = [
        "# AI Image Annotation & Quality Assurance Report",
        f"_Generated on {timestamp}_",
        "",
    ]

    if validation_report is not None:
        lines.extend(
            [
                "## 1. Annotation Validation Summary",
                f"- **Total Images Checked:** {validation_report.total_images}",
                f"- **Total Bounding Boxes:** {validation_report.total_annotations}",
                f"- **Valid Annotations:** {validation_report.valid_annotations}",
                f"- **Invalid Annotations:** {validation_report.invalid_annotations}",
                f"- **File-Level Errors:** {validation_report.file_level_errors}",
                f"- **Validation Pass Rate:** {validation_report.validation_pass_percentage:.2f}%",
                "",
            ]
        )
        if validation_report.error_type_counts:
            lines.append("### Error Type Breakdown")
            lines.append("| Error Type | Count |")
            lines.append("| --- | ---: |")
            for err_type, count in sorted(validation_report.error_type_counts.items()):
                lines.append(f"| {err_type} | {count} |")
            lines.append("")

    if quality_results is not None:
        total = len(quality_results)
        flagged = sum(1 for r in quality_results if r.flags)
        lines.extend(
            [
                "## 2. Image Quality Assessment Summary",
                f"- **Total Images Analyzed:** {total}",
                f"- **Passed All Checks:** {total - flagged}",
                f"- **Flagged for Review:** {flagged}",
                f"- **Too Dark:** {sum(1 for r in quality_results if r.is_too_dark)}",
                f"- **Too Bright:** {sum(1 for r in quality_results if r.is_too_bright)}",
                f"- **Blurry:** {sum(1 for r in quality_results if r.is_blurry)}",
                f"- **Low Resolution:** {sum(1 for r in quality_results if r.is_low_resolution)}",
                f"- **Low Contrast:** {sum(1 for r in quality_results if r.is_low_contrast)}",
                "",
            ]
        )

    if evaluation_report is not None:
        lines.extend(
            [
                "## 3. Annotation Evaluation Summary",
                f"- **IoU Threshold:** {evaluation_report.iou_threshold:.2f}",
                f"- **Images Evaluated:** {evaluation_report.images_evaluated}",
                f"- **Ground Truth Boxes:** {evaluation_report.total_gt_boxes}",
                f"- **Candidate Boxes:** {evaluation_report.total_pred_boxes}",
                f"- **True Positives (TP):** {evaluation_report.true_positives}",
                f"- **False Positives (FP):** {evaluation_report.false_positives}",
                f"- **False Negatives (FN):** {evaluation_report.false_negatives}",
                f"- **Precision:** {evaluation_report.precision:.4f}",
                f"- **Recall:** {evaluation_report.recall:.4f}",
                f"- **F1 Score:** {evaluation_report.f1_score:.4f}",
                f"- **Mean IoU (Matched Pairs):** {evaluation_report.mean_iou:.4f}",
                f"- **Class-Label Agreement:** {evaluation_report.class_label_agreement * 100:.2f}%",
                "",
            ]
        )

    markdown_text = "\n".join(lines)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown_text, encoding="utf-8")
    return markdown_text


def save_qa_json_report(
    validation_report: Optional[ValidationReport] = None,
    quality_results: Optional[List[ImageQualityResult]] = None,
    evaluation_report: Optional[DatasetEvaluationReport] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Serialize QA results into a structured JSON report."""
    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    if validation_report is not None:
        payload["validation"] = validation_report.to_dict()
    if quality_results is not None:
        payload["image_quality"] = [r.to_dict() for r in quality_results]
    if evaluation_report is not None:
        payload["evaluation"] = evaluation_report.to_dict()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
