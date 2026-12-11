"""Tests for Stage 5: Annotation evaluation (IoU, matching, precision, recall)."""

import pytest

from src.annotation_evaluator import (
    evaluate_annotation_sets,
    evaluate_directories,
    load_annotations_map_from_coco,
)


def test_evaluation_metrics_and_label_agreement():
    gt = {
        "img1.jpg": [
            {"label": "Bottle", "bbox": [10, 10, 110, 110]},
            {"label": "Cup", "bbox": [200, 50, 260, 120]},
        ]
    }
    candidate = {
        "img1.jpg": [
            {"label": "Bottle", "bbox": [15, 15, 110, 110]},  # High IoU, same label -> TP
            {"label": "Bottle", "bbox": [200, 50, 260, 120]}, # Exact box, wrong label -> FP & FN
            {"label": "Bag", "bbox": [300, 300, 350, 350]},   # Extra unmatched -> FP
        ]
    }

    report = evaluate_annotation_sets(gt, candidate, iou_threshold=0.5)
    assert report.true_positives == 1
    assert report.false_positives == 2
    assert report.false_negatives == 1
    assert report.geometric_matches == 2
    assert report.label_agreements == 1
    assert round(report.class_label_agreement, 4) == 0.5
    assert round(report.precision, 4) == round(1 / 3, 4)
    assert round(report.recall, 4) == 0.5


def test_self_comparison_is_blocked(tmp_path):
    with pytest.raises(ValueError, match="Self-comparison is blocked"):
        evaluate_directories(tmp_path, tmp_path)

    same_map = {"a.jpg": [{"label": "Cup", "bbox": [0, 0, 50, 50]}]}
    with pytest.raises(ValueError, match="against itself"):
        evaluate_annotation_sets(same_map, same_map)


def test_coco_loader_converts_xywh_to_xyxy():
    coco = {
        "images": [{"id": 1, "file_name": "b.jpg", "relative_path": "dataset/images/Bottle/b.jpg"}],
        "categories": [{"id": 1, "name": "Bottle"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 40, 60]}],
    }
    loaded = load_annotations_map_from_coco(coco)
    assert loaded["dataset/images/Bottle/b.jpg"] == [
        {"label": "Bottle", "bbox": [10.0, 20.0, 50.0, 80.0]}
    ]
