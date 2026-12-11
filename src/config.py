"""Shared configuration, paths, and category/metadata utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

# Base project paths (resolved relative to repository root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
ANNOTATIONS_DIR = DATASET_DIR / "annotations"
METADATA_CSV_PATH = DATASET_DIR / "metadata.csv"
CATEGORIES_JSON_PATH = DATASET_DIR / "categories.json"
CACHE_DIR = DATASET_DIR / ".cache"

EXAMPLES_DIR = PROJECT_ROOT / "examples"
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"

DEFAULT_CATEGORIES: List[str] = [
    "Bottle",
    "Cup",
    "Phone",
    "Book",
    "Chair",
    "Bag",
]

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

METADATA_COLUMNS: List[str] = [
    "filename",
    "original_url",
    "source_website",
    "creator",
    "license_name",
    "license_url",
    "download_date",
    "category",
    "relative_path",
    "sha256",
]


def ensure_project_directories() -> None:
    """Create required dataset, reports, and examples directories if missing."""
    for directory in (
        DATASET_DIR,
        IMAGES_DIR,
        ANNOTATIONS_DIR,
        EXAMPLES_DIR,
        REPORTS_DIR,
        DOCS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    for category in load_categories():
        (IMAGES_DIR / category).mkdir(parents=True, exist_ok=True)


def sanitize_category_name(name: str) -> str:
    """Normalize and validate a category name for safe filesystem usage."""
    cleaned = re.sub(r"\s+", " ", name.strip())
    if not cleaned:
        raise ValueError("Category name cannot be empty.")
    if not re.match(r"^[A-Za-z0-9 _-]+$", cleaned):
        raise ValueError(
            "Category name may only contain letters, numbers, spaces, hyphens, and underscores."
        )
    return cleaned


def load_categories(categories_path: Path = CATEGORIES_JSON_PATH, images_dir: Path = IMAGES_DIR) -> List[str]:
    """Load configured categories, preserving defaults and any existing category folders."""
    categories: List[str] = []

    if categories_path.exists():
        try:
            data = json.loads(categories_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, str) and item.strip() and item.strip() not in categories:
                        categories.append(item.strip())
        except (json.JSONDecodeError, OSError):
            pass

    if not categories:
        categories = list(DEFAULT_CATEGORIES)

    # Also include any existing subdirectories in dataset/images
    if images_dir.exists():
        for entry in sorted(images_dir.iterdir()):
            if entry.is_dir() and not entry.name.startswith(".") and entry.name not in categories:
                categories.append(entry.name)

    return categories


def save_categories(categories: List[str], categories_path: Path = CATEGORIES_JSON_PATH) -> None:
    """Persist the category list to JSON."""
    categories_path.parent.mkdir(parents=True, exist_ok=True)
    categories_path.write_text(json.dumps(categories, indent=2), encoding="utf-8")


def add_category(
    name: str,
    categories_path: Path = CATEGORIES_JSON_PATH,
    images_dir: Path = IMAGES_DIR,
) -> List[str]:
    """Register a new category and create its folder under dataset/images."""
    clean_name = sanitize_category_name(name)
    categories = load_categories(categories_path=categories_path, images_dir=images_dir)

    existing_lower = {c.lower() for c in categories}
    if clean_name.lower() in existing_lower:
        raise ValueError(f"Category '{clean_name}' already exists.")

    categories.append(clean_name)
    (images_dir / clean_name).mkdir(parents=True, exist_ok=True)
    save_categories(categories, categories_path=categories_path)
    return categories
