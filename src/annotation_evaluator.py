"""Annotation evaluation module comparing a candidate annotation set against human-verified ground truth.

Evaluation Methodology
----------------------
1. **Ground Truth Selection:** Ground truth consists of human-verified annotations
   (`verified == True`) unless an external ground-truth dataset is explicitly supplied.
2. **Self-Comparison Guard:** Refuses to evaluate a directory or file against itself so
   metrics cannot be trivially inflated to 100%.
3. **One-to-One Bounding-Box Matching:** Within each image, pairwise Intersection over
   Union (IoU) values are computed between all ground-truth boxes and all candidate boxes.
   Pairs are matched greedily in descending order of IoU subject to `IoU >= iou_threshold`
   (default `0.50`), ensuring each ground-truth box and each candidate box is matched at
   most once.
4. **Class-Label Agreement & Detection Metrics:**
   - **Class-Label Agreement:** Among geometrically matched pairs (`IoU >= iou_threshold`),
     the fraction whose category labels match.
   - **True Positive (TP):** A matched pair with `IoU >= iou_threshold` AND matching label.
   - **False Positive (FP):** A candidate box without a class-consistent TP match (either
     poor localization `IoU < iou_threshold` or wrong class label).
   - **False Negative (FN):** A ground-truth box without a class-consistent TP match.
   - **Precision:** `TP / (TP + FP)`
   - **Recall:** `TP / (TP + FN)`
   - **F1 Score:** `2 * Precision * Recall / (Precision + Recall)`
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.annotation_validator import compute_box_iou

EVALUATION_METHODOLOGY = """
### Evaluation Methodology
- **Ground Truth vs. Candidate:** Compares an independent candidate annotation set (e.g., from a second annotator, model output, or imported COCO/JSON set) against **human-verified** ground truth. Self-comparison is blocked.
- **Intersection over Union (IoU):** $\\text{IoU}(A, B) = \\frac{\\text{Area}(A \\cap B)}{\\text{Area}(A \\cup B)} \\in [0, 1]$.
- **1-to-1 Greedy Matching:** All candidate/ground-truth box pairs in the same image are ranked by IoU descending. A pair is matched geometrically if $\\text{IoU} \\ge \\tau$ (default $\\tau = 0.50$) and neither box is already matched.
- **Class-Label Agreement:** Percentage of geometrically matched pairs where the candidate label equals the ground-truth label.
- **Precision & Recall:** True Positives (TP) require both $\\text{IoU} \\ge \\tau$ and matching class labels. Unmatched or mislabeled candidate boxes count as False Positives (FP); unmatched ground-truth boxes count as False Negatives (FN).
  - $\\text{Precision} = \\frac{TP}{TP + FP}$
  - $\\text{Recall} = \\frac{TP}{TP + FN}$
  - $\\text{F1} = \\frac{2 \\cdot \\text{Precision} \\cdot \\text{Recall}}{\\text{Precision} + \\text{Recall}}$
""".strip()


@dataclass
class BoxMatchDetail:
    """Detailed match record for a pair or unmatched box in an image."""

    image_key: str
    gt_label: Optional[str]
    pred_label: Optional[str]
    gt_bbox: Optional[List[float]]
    pred_bbox: Optional[List[float]]
    iou: float
    outcome: str  # "TP", "FP (Low IoU / Extra)", "FP (Label Mismatch)", "FN"
    label_agreed: Optional[bool] = None


@dataclass
class ImageEvaluationSummary:
    """Per-image evaluation breakdown."""

    image_key: str
    gt_count: int
    pred_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    geometric_matches: int
    label_agreements: int
    mean_iou: float
    precision: float
    recall: float
    details: List[BoxMatchDetail] = field(default_factory=list)


@dataclass
class DatasetEvaluationReport:
    """Aggregate evaluation metrics across all evaluated images."""

    iou_threshold: float
    images_evaluated: int
    total_gt_boxes: int
    total_pred_boxes: int
    true_positives: int
    false_positives: int
    false_negatives: int
    geometric_matches: int
    label_agreements: int
    precision: float
    recall: float
    f1_score: float
    mean_iou: float
    class_label_agreement: float
    per_class_metrics: List[Dict[str, Any]] = field(default_factory=list)
    per_image_summaries: List[ImageEvaluationSummary] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iou_threshold": self.iou_threshold,
            "images_evaluated": self.images_evaluated,
            "total_gt_boxes": self.total_gt_boxes,
            "total_pred_boxes": self.total_pred_boxes,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "geometric_matches": self.geometric_matches,
            "label_agreements": self.label_agreements,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1_score, 4),
            "mean_iou": round(self.mean_iou, 4),
            "class_label_agreement": round(self.class_label_agreement, 4),
            "per_class_metrics": self.per_class_metrics,
            "per_image_summaries": [
                {
                    "image_key": s.image_key,
                    "gt_count": s.gt_count,
                    "pred_count": s.pred_count,
                    "true_positives": s.true_positives,
                    "false_positives": s.false_positives,
                    "false_negatives": s.false_negatives,
                    "mean_iou": round(s.mean_iou, 4),
                    "precision": round(s.precision, 4),
                    "recall": round(s.recall, 4),
                }
                for s in self.per_image_summaries
            ],
        }


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def evaluate_image_boxes(
    image_key: str,
    gt_boxes: Sequence[Dict[str, Any]],
    pred_boxes: Sequence[Dict[str, Any]],
    iou_threshold: float = 0.5,
) -> ImageEvaluationSummary:
    """Evaluate candidate bounding boxes against ground-truth boxes for one image."""
    # Step 1: Compute all pairwise IoUs >= threshold and sort descending
    pair_candidates: List[Tuple[float, int, int]] = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pred in enumerate(pred_boxes):
            iou = compute_box_iou(gt["bbox"], pred["bbox"])
            if iou >= iou_threshold:
                # Slight tie-break bonus if labels agree at equal IoU
                same_label = 1 if str(gt.get("label", "")).strip().lower() == str(pred.get("label", "")).strip().lower() else 0
                pair_candidates.append((iou + same_label * 1e-6, gi, pi))

    pair_candidates.sort(key=lambda item: item[0], reverse=True)

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    details: List[BoxMatchDetail] = []
    matched_ious: List[float] = []

    tp = 0
    fp = 0
    fn = 0
    geo_matches = 0
    label_agreements = 0

    for _, gi, pi in pair_candidates:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)

        gt_box = gt_boxes[gi]
        pred_box = pred_boxes[pi]
        actual_iou = compute_box_iou(gt_box["bbox"], pred_box["bbox"])
        gt_label = str(gt_box.get("label", "")).strip()
        pred_label = str(pred_box.get("label", "")).strip()
        agreed = gt_label.lower() == pred_label.lower()

        geo_matches += 1
        matched_ious.append(actual_iou)

        if agreed:
            tp += 1
            label_agreements += 1
            outcome = "TP"
        else:
            fp += 1
            fn += 1
            outcome = "FP (Label Mismatch)"

        details.append(
            BoxMatchDetail(
                image_key=image_key,
                gt_label=gt_label,
                pred_label=pred_label,
                gt_bbox=[float(v) for v in gt_box["bbox"]],
                pred_bbox=[float(v) for v in pred_box["bbox"]],
                iou=round(actual_iou, 4),
                outcome=outcome,
                label_agreed=agreed,
            )
        )

    # Unmatched predictions -> False Positives
    for pi, pred_box in enumerate(pred_boxes):
        if pi in matched_pred:
            continue
        best_iou = max(
            (compute_box_iou(gt_box["bbox"], pred_box["bbox"]) for gt_box in gt_boxes),
            default=0.0,
        )
        fp += 1
        details.append(
            BoxMatchDetail(
                image_key=image_key,
                gt_label=None,
                pred_label=str(pred_box.get("label", "")).strip(),
                gt_bbox=None,
                pred_bbox=[float(v) for v in pred_box["bbox"]],
                iou=round(best_iou, 4),
                outcome="FP (Low IoU / Extra)",
                label_agreed=None,
            )
        )

    # Unmatched ground truths -> False Negatives
    for gi, gt_box in enumerate(gt_boxes):
        if gi in matched_gt:
            continue
        best_iou = max(
            (compute_box_iou(gt_box["bbox"], pred_box["bbox"]) for pred_box in pred_boxes),
            default=0.0,
        )
        fn += 1
        details.append(
            BoxMatchDetail(
                image_key=image_key,
                gt_label=str(gt_box.get("label", "")).strip(),
                pred_label=None,
                gt_bbox=[float(v) for v in gt_box["bbox"]],
                pred_bbox=None,
                iou=round(best_iou, 4),
                outcome="FN",
                label_agreed=None,
            )
        )

    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)

    return ImageEvaluationSummary(
        image_key=image_key,
        gt_count=len(gt_boxes),
        pred_count=len(pred_boxes),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        geometric_matches=geo_matches,
        label_agreements=label_agreements,
        mean_iou=mean_iou,
        precision=precision,
        recall=recall,
        details=details,
    )


def load_annotations_map_from_dir(
    annotations_dir: Path,
    verified_only: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load `{image_key: [box_dicts]}` from a directory of per-image annotation JSON files."""
    if not annotations_dir.exists():
        return {}

    mapping: Dict[str, List[Dict[str, Any]]] = {}
    for ann_file in sorted(annotations_dir.glob("*.json")):
        try:
            data = json.loads(ann_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or "annotations" not in data:
            continue
        if verified_only and not bool(data.get("verified", False)):
            continue

        key = str(data.get("relative_path") or data.get("image_filename") or ann_file.stem).strip()
        boxes = [
            b
            for b in (data.get("annotations") or [])
            if isinstance(b, dict) and isinstance(b.get("bbox"), list) and len(b["bbox"]) == 4
        ]
        mapping[key] = boxes
    return mapping


def load_annotations_map_from_coco(coco_data: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Load `{image_key: [box_dicts]}` from a COCO-format JSON dictionary."""
    images_by_id = {
        img["id"]: str(img.get("relative_path") or img.get("file_name") or img["id"])
        for img in coco_data.get("images", [])
        if "id" in img
    }
    cats_by_id = {
        cat["id"]: str(cat.get("name", ""))
        for cat in coco_data.get("categories", [])
        if "id" in cat
    }

    mapping: Dict[str, List[Dict[str, Any]]] = {name: [] for name in images_by_id.values()}
    for ann in coco_data.get("annotations", []):
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        bbox = ann.get("bbox")
        if img_id not in images_by_id or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        x, y, w, h = [float(v) for v in bbox]
        key = images_by_id[img_id]
        mapping.setdefault(key, []).append(
            {
                "label": cats_by_id.get(cat_id, str(cat_id)),
                "bbox": [x, y, x + w, y + h],
            }
        )
    return mapping


def evaluate_annotation_sets(
    ground_truth_map: Dict[str, List[Dict[str, Any]]],
    candidate_map: Dict[str, List[Dict[str, Any]]],
    iou_threshold: float = 0.5,
) -> DatasetEvaluationReport:
    """Evaluate a candidate annotation mapping against a ground-truth mapping."""
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0.0, 1.0].")
    if ground_truth_map is candidate_map:
        raise ValueError("Refusing to evaluate an annotation set against itself.")
    if not ground_truth_map:
        raise ValueError("Ground-truth annotation set is empty. Mark annotations as verified first.")

    # Match keys either directly or by basename fallback
    gt_by_basename = {Path(k).name: k for k in ground_truth_map}
    normalized_pred: Dict[str, List[Dict[str, Any]]] = {}
    for pred_key, boxes in candidate_map.items():
        if pred_key in ground_truth_map:
            normalized_pred[pred_key] = boxes
        elif Path(pred_key).name in gt_by_basename:
            normalized_pred[gt_by_basename[Path(pred_key).name]] = boxes
        else:
            normalized_pred[pred_key] = boxes

    all_keys = sorted(set(ground_truth_map.keys()) | set(normalized_pred.keys()))
    per_image: List[ImageEvaluationSummary] = []

    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_geo = 0
    total_agree = 0
    weighted_iou_sum = 0.0

    class_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0})

    for key in all_keys:
        gt_boxes = ground_truth_map.get(key, [])
        pred_boxes = normalized_pred.get(key, [])
        summary = evaluate_image_boxes(key, gt_boxes, pred_boxes, iou_threshold=iou_threshold)
        per_image.append(summary)

        total_gt += summary.gt_count
        total_pred += summary.pred_count
        total_tp += summary.true_positives
        total_fp += summary.false_positives
        total_fn += summary.false_negatives
        total_geo += summary.geometric_matches
        total_agree += summary.label_agreements
        weighted_iou_sum += summary.mean_iou * summary.geometric_matches

        for detail in summary.details:
            if detail.outcome == "TP" and detail.gt_label:
                class_stats[detail.gt_label]["tp"] += 1
                class_stats[detail.gt_label]["gt"] += 1
                class_stats[detail.gt_label]["pred"] += 1
            elif detail.outcome == "FP (Label Mismatch)":
                if detail.gt_label:
                    class_stats[detail.gt_label]["fn"] += 1
                    class_stats[detail.gt_label]["gt"] += 1
                if detail.pred_label:
                    class_stats[detail.pred_label]["fp"] += 1
                    class_stats[detail.pred_label]["pred"] += 1
            elif detail.outcome == "FP (Low IoU / Extra)" and detail.pred_label:
                class_stats[detail.pred_label]["fp"] += 1
                class_stats[detail.pred_label]["pred"] += 1
            elif detail.outcome == "FN" and detail.gt_label:
                class_stats[detail.gt_label]["fn"] += 1
                class_stats[detail.gt_label]["gt"] += 1

    precision = _safe_div(total_tp, total_tp + total_fp)
    recall = _safe_div(total_tp, total_tp + total_fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    mean_iou = _safe_div(weighted_iou_sum, total_geo)
    label_agreement = _safe_div(total_agree, total_geo)

    per_class_rows: List[Dict[str, Any]] = []
    for cls_name in sorted(class_stats.keys()):
        st_row = class_stats[cls_name]
        c_prec = _safe_div(st_row["tp"], st_row["tp"] + st_row["fp"])
        c_rec = _safe_div(st_row["tp"], st_row["tp"] + st_row["fn"])
        c_f1 = _safe_div(2 * c_prec * c_rec, c_prec + c_rec)
        per_class_rows.append(
            {
                "category": cls_name,
                "gt_boxes": st_row["gt"],
                "candidate_boxes": st_row["pred"],
                "tp": st_row["tp"],
                "fp": st_row["fp"],
                "fn": st_row["fn"],
                "precision": round(c_prec, 4),
                "recall": round(c_rec, 4),
                "f1_score": round(c_f1, 4),
            }
        )

    return DatasetEvaluationReport(
        iou_threshold=iou_threshold,
        images_evaluated=len(all_keys),
        total_gt_boxes=total_gt,
        total_pred_boxes=total_pred,
        true_positives=total_tp,
        false_positives=total_fp,
        false_negatives=total_fn,
        geometric_matches=total_geo,
        label_agreements=total_agree,
        precision=precision,
        recall=recall,
        f1_score=f1,
        mean_iou=mean_iou,
        class_label_agreement=label_agreement,
        per_class_metrics=per_class_rows,
        per_image_summaries=per_image,
    )


def evaluate_directories(
    ground_truth_dir: Path,
    candidate_dir: Path,
    iou_threshold: float = 0.5,
    verified_only_gt: bool = True,
) -> DatasetEvaluationReport:
    """Compare two annotation directories while blocking self-comparison."""
    if ground_truth_dir.resolve() == candidate_dir.resolve():
        raise ValueError(
            "Ground-truth directory and candidate directory are identical. "
            "Self-comparison is blocked."
        )
    gt_map = load_annotations_map_from_dir(ground_truth_dir, verified_only=verified_only_gt)
    pred_map = load_annotations_map_from_dir(candidate_dir, verified_only=False)
    return evaluate_annotation_sets(gt_map, pred_map, iou_threshold=iou_threshold)


def evaluation_report_to_dataframe(report: DatasetEvaluationReport) -> pd.DataFrame:
    """Convert per-image evaluation summaries into a Pandas DataFrame."""
    rows = [
        {
            "image_key": s.image_key,
            "gt_boxes": s.gt_count,
            "candidate_boxes": s.pred_count,
            "tp": s.true_positives,
            "fp": s.false_positives,
            "fn": s.false_negatives,
            "mean_iou": round(s.mean_iou, 4),
            "precision": round(s.precision, 4),
            "recall": round(s.recall, 4),
        }
        for s in report.per_image_summaries
    ]
    return pd.DataFrame(rows)
