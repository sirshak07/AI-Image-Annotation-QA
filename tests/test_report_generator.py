"""Tests for Stage 6: Export options (COCO, CSV, previews ZIP) and QA reports."""

import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image

from src.annotation_tool import add_bounding_box, load_image_annotation, save_image_annotation, set_verification_status
from src.annotation_validator import validate_dataset
from src.image_collector import add_uploaded_image
from src.report_generator import (
    export_annotated_previews,
    export_annotations_csv,
    export_coco_json,
    generate_qa_markdown_report,
)


def test_exports_preserve_licenses(tmp_path: Path):
    images_dir = tmp_path / "dataset" / "images"
    ann_dir = tmp_path / "dataset" / "annotations"
    meta_path = tmp_path / "dataset" / "metadata.csv"

    buf = BytesIO()
    Image.new("RGB", (300, 200), color=(90, 140, 190)).save(buf, format="JPEG")
    ok, _, _ = add_uploaded_image(
        image_bytes=buf.getvalue(),
        original_filename="test_cup.jpg",
        category="Cup",
        creator="Portfolio Author",
        license_name="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        images_dir=images_dir,
        metadata_path=meta_path,
    )
    assert ok

    img_file = next((images_dir / "Cup").glob("*.jpg"))
    rel_path = f"dataset/images/Cup/{img_file.name}"

    ann = load_image_annotation(rel_path, image_abs_path=img_file, annotations_dir=ann_dir)
    ann = add_bounding_box(ann, "Cup", 40, 30, 200, 180)
    ann = set_verification_status(ann, True, reviewer="Reviewer")
    save_image_annotation(ann, annotations_dir=ann_dir)

    coco = export_coco_json(annotations_dir=ann_dir, metadata_path=meta_path)
    assert len(coco["images"]) == 1
    assert coco["images"][0]["license_name"] == "CC BY 4.0"
    assert coco["images"][0]["creator"] == "Portfolio Author"
    assert coco["annotations"][0]["bbox"] == [40.0, 30.0, 160.0, 150.0]

    df_csv = export_annotations_csv(annotations_dir=ann_dir, metadata_path=meta_path)
    assert len(df_csv) == 1
    assert df_csv.iloc[0]["license_name"] == "CC BY 4.0"

    saved_previews, zip_bytes = export_annotated_previews(
        output_dir=tmp_path / "previews",
        annotations_dir=ann_dir,
        metadata_path=meta_path,
        project_root=tmp_path,
    )
    assert len(saved_previews) == 1
    with zipfile.ZipFile(BytesIO(zip_bytes), "r") as zf:
        assert "LICENSE_AND_ATTRIBUTION.csv" in zf.namelist()

    val_report = validate_dataset(annotations_dir=ann_dir, project_root=tmp_path)
    md = generate_qa_markdown_report(validation_report=val_report)
    assert "Validation Pass Rate" in md
