"""Tests for Stage 2: Manual bounding-box annotation management and rendering."""

from pathlib import Path

from PIL import Image

from src.annotation_tool import (
    add_bounding_box,
    delete_bounding_box,
    load_image_annotation,
    render_annotated_image,
    save_image_annotation,
    set_verification_status,
    update_bounding_box,
)


def test_annotation_crud_and_persistence(tmp_path: Path):
    img_path = tmp_path / "Cup" / "cup_sample.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 300), color=(200, 200, 200)).save(img_path)

    ann_dir = tmp_path / "annotations"
    rel_path = "dataset/images/Cup/cup_sample.jpg"

    ann = load_image_annotation(rel_path, image_abs_path=img_path, annotations_dir=ann_dir)
    assert ann["image_width"] == 400
    assert ann["image_height"] == 300
    assert ann["status"] == "unannotated"

    ann = add_bounding_box(ann, "Cup", 50, 40, 200, 220)
    ann = add_bounding_box(ann, "Cup", 250, 80, 360, 240)
    assert len(ann["annotations"]) == 2

    ann = update_bounding_box(ann, 0, "Bottle", 55, 45, 205, 225)
    assert ann["annotations"][0]["label"] == "Bottle"
    assert ann["annotations"][0]["bbox"] == [55.0, 45.0, 205.0, 225.0]

    ann = set_verification_status(ann, True, reviewer="QA Lead")
    saved = save_image_annotation(ann, annotations_dir=ann_dir)
    assert saved.exists()

    reloaded = load_image_annotation(rel_path, image_abs_path=img_path, annotations_dir=ann_dir)
    assert reloaded["verified"] is True
    assert reloaded["status"] == "verified"
    assert len(reloaded["annotations"]) == 2

    rendered = render_annotated_image(img_path, reloaded["annotations"])
    assert rendered.size == (400, 300)

    after_del = delete_bounding_box(reloaded, 1)
    assert len(after_del["annotations"]) == 1
