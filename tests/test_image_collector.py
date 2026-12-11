"""Tests for Stage 1: Legal image collection, license verification, deduplication, and uploads."""

from io import BytesIO
from pathlib import Path

from PIL import Image

from src.config import add_category, load_categories
from src.image_collector import (
    add_uploaded_image,
    load_metadata,
    verify_license,
)


def _make_sample_png_bytes(width: int = 120, height: int = 100, color=(40, 120, 200)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_verify_license_priorities_and_rejections():
    cc0 = verify_license("CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/")
    assert cc0.permitted and cc0.priority == 0

    pd = verify_license("Public domain")
    assert pd.permitted and pd.priority == 0

    cc_by = verify_license("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", creator="Jane Doe")
    assert cc_by.permitted and cc_by.priority == 1

    cc_by_missing_creator = verify_license("CC BY 4.0", creator="")
    assert not cc_by_missing_creator.permitted

    nc = verify_license("CC BY-NC 4.0", creator="Jane Doe")
    assert not nc.permitted

    nd = verify_license("CC BY-ND 4.0", creator="Jane Doe")
    assert not nd.permitted

    unknown = verify_license("")
    assert not unknown.permitted


def test_upload_deduplication_and_metadata(tmp_path: Path):
    images_dir = tmp_path / "images"
    meta_path = tmp_path / "metadata.csv"
    img_bytes = _make_sample_png_bytes(160, 120)

    ok1, msg1, rel1 = add_uploaded_image(
        image_bytes=img_bytes,
        original_filename="my_bottle.png",
        category="Bottle",
        creator="Alice",
        license_name="CC0 1.0",
        images_dir=images_dir,
        metadata_path=meta_path,
    )
    assert ok1, msg1
    assert rel1 is not None
    assert (images_dir / "Bottle").exists()

    # Uploading identical bytes under a different filename must be rejected as duplicate
    ok2, msg2, _ = add_uploaded_image(
        image_bytes=img_bytes,
        original_filename="duplicate_bottle.png",
        category="Bottle",
        creator="Alice",
        license_name="CC0 1.0",
        images_dir=images_dir,
        metadata_path=meta_path,
    )
    assert not ok2
    assert "Duplicate" in msg2

    df = load_metadata(meta_path)
    assert len(df) == 1
    assert df.iloc[0]["creator"] == "Alice"
    assert df.iloc[0]["category"] == "Bottle"


def test_add_category(tmp_path: Path):
    cats_path = tmp_path / "categories.json"
    images_dir = tmp_path / "images"
    cats = add_category("Laptop", categories_path=cats_path, images_dir=images_dir)
    assert "Laptop" in cats
    assert (images_dir / "Laptop").is_dir()
    loaded = load_categories(categories_path=cats_path, images_dir=images_dir)
    assert "Laptop" in loaded
