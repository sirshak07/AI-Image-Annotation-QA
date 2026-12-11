"""Manual image annotation management, bounding-box persistence, and visual rendering.

Annotations are stored as one JSON file per image under `dataset/annotations/`
using pixel coordinates `[x_min, y_min, x_max, y_max]`.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from src.config import (
    ANNOTATIONS_DIR,
    IMAGES_DIR,
    PROJECT_ROOT,
    SUPPORTED_IMAGE_EXTENSIONS,
    ensure_project_directories,
    load_categories,
)

# Distinct, accessible bounding-box palette (RGB tuples)
CATEGORY_COLOR_PALETTE: List[Tuple[int, int, int]] = [
    (239, 68, 68),    # Red
    (59, 130, 246),   # Blue
    (16, 185, 129),   # Emerald
    (245, 158, 11),   # Amber
    (139, 92, 246),   # Violet
    (236, 72, 153),   # Pink
    (20, 184, 166),   # Teal
    (249, 115, 22),   # Orange
]


@dataclass
class DatasetImageRecord:
    """Represents one image file in the dataset and its annotation state."""

    relative_path: str
    absolute_path: Path
    filename: str
    category: str
    annotation_path: Path
    status: str
    verified: bool
    box_count: int


def get_category_color(category: str, categories: Optional[List[str]] = None) -> Tuple[int, int, int]:
    """Return a consistent RGB color for a category label."""
    cats = categories if categories is not None else load_categories()
    if category in cats:
        idx = cats.index(category)
    else:
        idx = sum(ord(ch) for ch in category)
    return CATEGORY_COLOR_PALETTE[idx % len(CATEGORY_COLOR_PALETTE)]


def annotation_path_for_image(
    image_rel_path: str,
    annotations_dir: Path = ANNOTATIONS_DIR,
) -> Path:
    """Compute a deterministic, collision-free JSON annotation path for an image."""
    p = Path(image_rel_path)
    # Include parent folder (category) in the stem to avoid filename collisions across categories
    parent_name = p.parent.name if p.parent.name else "root"
    safe_name = f"{parent_name}__{p.stem}.json"
    return annotations_dir / safe_name


def discover_dataset_images(
    images_dir: Path = IMAGES_DIR,
    annotations_dir: Path = ANNOTATIONS_DIR,
) -> List[DatasetImageRecord]:
    """Scan `dataset/images/` and pair every image with its annotation summary."""
    ensure_project_directories()
    records: List[DatasetImageRecord] = []
    if not images_dir.exists():
        return records

    for img_path in sorted(images_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue

        try:
            rel_path = img_path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            rel_path = img_path.as_posix()

        category = img_path.parent.name if img_path.parent != images_dir else "Uncategorized"
        ann_path = annotation_path_for_image(rel_path, annotations_dir=annotations_dir)

        status = "unannotated"
        verified = False
        box_count = 0

        if ann_path.exists():
            try:
                data = json.loads(ann_path.read_text(encoding="utf-8"))
                boxes = data.get("annotations", [])
                box_count = len(boxes) if isinstance(boxes, list) else 0
                verified = bool(data.get("verified", False))
                status = str(data.get("status", "annotated" if box_count > 0 else "unannotated"))
            except (json.JSONDecodeError, OSError):
                status = "invalid"

        records.append(
            DatasetImageRecord(
                relative_path=rel_path,
                absolute_path=img_path,
                filename=img_path.name,
                category=category,
                annotation_path=ann_path,
                status=status,
                verified=verified,
                box_count=box_count,
            )
        )

    return records


def get_image_dimensions(image_path: Path) -> Tuple[int, int]:
    """Return `(width, height)` of an image using Pillow."""
    with Image.open(image_path) as img:
        return img.width, img.height


def load_image_annotation(
    image_rel_path: str,
    image_abs_path: Optional[Path] = None,
    annotations_dir: Path = ANNOTATIONS_DIR,
) -> Dict[str, Any]:
    """Load an image's annotation dictionary, or initialize an empty template."""
    ann_path = annotation_path_for_image(image_rel_path, annotations_dir=annotations_dir)
    if ann_path.exists():
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        if "annotations" not in data or not isinstance(data["annotations"], list):
            data["annotations"] = []
        return data

    abs_path = image_abs_path or (PROJECT_ROOT / image_rel_path)
    width, height = (0, 0)
    if abs_path.exists():
        width, height = get_image_dimensions(abs_path)

    return {
        "image_filename": Path(image_rel_path).name,
        "relative_path": Path(image_rel_path).as_posix(),
        "image_width": width,
        "image_height": height,
        "status": "unannotated",
        "verified": False,
        "reviewed_by": "",
        "updated_at": "",
        "annotations": [],
    }


def save_image_annotation(
    annotation_data: Dict[str, Any],
    annotations_dir: Path = ANNOTATIONS_DIR,
) -> Path:
    """Persist an image's annotation dictionary to JSON."""
    annotations_dir.mkdir(parents=True, exist_ok=True)
    rel_path = annotation_data.get("relative_path", "")
    if not rel_path:
        raise ValueError("Annotation data must include 'relative_path'.")

    # Reassign sequential IDs cleanly
    boxes = annotation_data.get("annotations", [])
    cleaned_boxes: List[Dict[str, Any]] = []
    for idx, box in enumerate(boxes, start=1):
        coords = box.get("bbox", [])
        if len(coords) != 4:
            raise ValueError(f"Bounding box #{idx} must have 4 coordinates [x1, y1, x2, y2].")
        x1, y1, x2, y2 = [round(float(c), 2) for c in coords]
        cleaned_boxes.append(
            {
                "id": idx,
                "label": str(box.get("label", "")).strip(),
                "bbox": [x1, y1, x2, y2],
            }
        )

    verified = bool(annotation_data.get("verified", False))
    if verified:
        status = "verified"
    elif annotation_data.get("status") == "reviewed":
        status = "reviewed"
    elif cleaned_boxes:
        status = "annotated"
    else:
        status = "unannotated"

    payload = {
        "image_filename": annotation_data.get("image_filename") or Path(rel_path).name,
        "relative_path": Path(rel_path).as_posix(),
        "image_width": int(annotation_data.get("image_width", 0)),
        "image_height": int(annotation_data.get("image_height", 0)),
        "status": status,
        "verified": verified,
        "reviewed_by": str(annotation_data.get("reviewed_by", "")).strip(),
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "annotations": cleaned_boxes,
    }

    ann_path = annotation_path_for_image(rel_path, annotations_dir=annotations_dir)
    ann_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return ann_path


def add_bounding_box(
    annotation_data: Dict[str, Any],
    label: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    normalize_order: bool = True,
) -> Dict[str, Any]:
    """Add a bounding box to an annotation dictionary (without fabricating data)."""
    if normalize_order:
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)
    else:
        x_min, y_min, x_max, y_max = x1, y1, x2, y2

    boxes = list(annotation_data.get("annotations", []))
    next_id = max((int(b.get("id", 0)) for b in boxes), default=0) + 1
    boxes.append(
        {
            "id": next_id,
            "label": label.strip(),
            "bbox": [round(float(x_min), 2), round(float(y_min), 2), round(float(x_max), 2), round(float(y_max), 2)],
        }
    )
    updated = dict(annotation_data)
    updated["annotations"] = boxes
    if not updated.get("verified"):
        updated["status"] = "annotated"
    return updated


def update_bounding_box(
    annotation_data: Dict[str, Any],
    box_index: int,
    label: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> Dict[str, Any]:
    """Edit an existing bounding box by zero-based index."""
    boxes = [dict(b) for b in annotation_data.get("annotations", [])]
    if box_index < 0 or box_index >= len(boxes):
        raise IndexError(f"Bounding box index {box_index} out of range.")

    x_min, x_max = min(x1, x2), max(x1, x2)
    y_min, y_max = min(y1, y2), max(y1, y2)
    boxes[box_index]["label"] = label.strip()
    boxes[box_index]["bbox"] = [
        round(float(x_min), 2),
        round(float(y_min), 2),
        round(float(x_max), 2),
        round(float(y_max), 2),
    ]
    updated = dict(annotation_data)
    updated["annotations"] = boxes
    return updated


def delete_bounding_box(annotation_data: Dict[str, Any], box_index: int) -> Dict[str, Any]:
    """Delete an existing bounding box by zero-based index."""
    boxes = [dict(b) for b in annotation_data.get("annotations", [])]
    if box_index < 0 or box_index >= len(boxes):
        raise IndexError(f"Bounding box index {box_index} out of range.")

    del boxes[box_index]
    updated = dict(annotation_data)
    updated["annotations"] = boxes
    if not boxes:
        updated["verified"] = False
        updated["status"] = "unannotated"
    return updated


def set_verification_status(
    annotation_data: Dict[str, Any],
    verified: bool,
    reviewer: str = "Human Reviewer",
) -> Dict[str, Any]:
    """Mark an image annotation as reviewed/verified or revert to unverified."""
    updated = dict(annotation_data)
    updated["verified"] = bool(verified)
    updated["reviewed_by"] = reviewer.strip() if verified else ""
    if verified:
        updated["status"] = "verified"
    elif updated.get("annotations"):
        updated["status"] = "annotated"
    else:
        updated["status"] = "unannotated"
    return updated


def render_annotated_image(
    image_path: Path,
    annotations: List[Dict[str, Any]],
    categories: Optional[List[str]] = None,
    highlight_index: Optional[int] = None,
) -> Image.Image:
    """Render bounding boxes and category labels onto a copy of the image."""
    with Image.open(image_path) as src:
        canvas = src.convert("RGB")

    draw = ImageDraw.Draw(canvas)
    line_width = max(2, min(canvas.width, canvas.height) // 200)
    font = ImageFont.load_default()

    for idx, ann in enumerate(annotations):
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox]
        label = str(ann.get("label", "Unlabeled")) or "Unlabeled"
        color = get_category_color(label, categories=categories)
        width = line_width + 2 if highlight_index == idx else line_width

        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

        tag_text = f"#{idx + 1} {label}"
        text_bbox = draw.textbbox((0, 0), tag_text, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]

        tag_x = max(0.0, x1)
        tag_y = max(0.0, y1 - th - 6)
        draw.rectangle([tag_x, tag_y, tag_x + tw + 8, tag_y + th + 6], fill=color)
        draw.text((tag_x + 4, tag_y + 3), tag_text, fill=(255, 255, 255), font=font)

    return canvas


def image_to_base64_data_url(image_path: Path, max_display_width: int = 900) -> Tuple[str, int, int, float]:
    """Encode an image as a JPEG data URL for the interactive HTML5 canvas.

    Returns `(data_url, orig_width, orig_height, scale_factor)`.
    """
    with Image.open(image_path) as img:
        orig_w, orig_h = img.width, img.height
        rgb = img.convert("RGB")
        if orig_w > max_display_width:
            scale = max_display_width / float(orig_w)
            disp_w = max_display_width
            disp_h = max(1, int(round(orig_h * scale)))
            rgb = rgb.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        else:
            scale = 1.0

        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", orig_w, orig_h, scale


def get_bbox_canvas_component():
    """Create and return the Streamlit v2 interactive bounding-box drawing component."""
    import streamlit as st

    html_code = """
    <div id="bbox-wrapper">
        <div id="bbox-toolbar">
            <span id="bbox-hint">Click and drag on the image to draw a bounding box.</span>
            <span id="bbox-coords"></span>
        </div>
        <canvas id="bbox-canvas"></canvas>
    </div>
    """

    css_code = """
    #bbox-wrapper {
        display: flex;
        flex-direction: column;
        gap: 6px;
        font-family: sans-serif;
    }
    #bbox-toolbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 13px;
        color: #94a3b8;
    }
    #bbox-canvas {
        border: 2px solid #334155;
        border-radius: 8px;
        cursor: crosshair;
        max-width: 100%;
        display: block;
    }
    """

    js_code = """
    export default function(component) {
        const { data, setTriggerValue, parentElement } = component;
        const canvas = parentElement.querySelector('#bbox-canvas');
        const coordsEl = parentElement.querySelector('#bbox-coords');
        const hintEl = parentElement.querySelector('#bbox-hint');
        if (!canvas || !data || !data.imageDataUrl) return;

        const ctx = canvas.getContext('2d');
        const img = new Image();
        const scale = data.scale || 1.0;
        const existingBoxes = data.boxes || [];
        const activeLabel = data.activeLabel || 'Object';
        const palette = data.colors || {};

        let drawing = false;
        let startX = 0;
        let startY = 0;
        let currentX = 0;
        let currentY = 0;

        function boxColor(label) {
            return palette[label] || '#3b82f6';
        }

        function redraw(previewRect = null) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

            existingBoxes.forEach((box, idx) => {
                const [x1, y1, x2, y2] = box.bbox;
                const sx1 = x1 * scale;
                const sy1 = y1 * scale;
                const sw = (x2 - x1) * scale;
                const sh = (y2 - y1) * scale;
                const color = boxColor(box.label);

                ctx.strokeStyle = color;
                ctx.lineWidth = 2.5;
                ctx.strokeRect(sx1, sy1, sw, sh);

                const tag = `#${idx + 1} ${box.label}`;
                ctx.font = 'bold 12px sans-serif';
                const textW = ctx.measureText(tag).width + 10;
                const tagY = Math.max(0, sy1 - 20);
                ctx.fillStyle = color;
                ctx.fillRect(sx1, tagY, textW, 20);
                ctx.fillStyle = '#ffffff';
                ctx.fillText(tag, sx1 + 5, tagY + 14);
            });

            if (previewRect) {
                const { x, y, w, h } = previewRect;
                ctx.save();
                ctx.strokeStyle = '#22c55e';
                ctx.lineWidth = 2.5;
                ctx.setLineDash([6, 4]);
                ctx.strokeRect(x, y, w, h);
                ctx.fillStyle = 'rgba(34, 197, 94, 0.15)';
                ctx.fillRect(x, y, w, h);
                ctx.restore();
            }
        }

        function getCanvasPoint(evt) {
            const rect = canvas.getBoundingClientRect();
            const ratioX = canvas.width / rect.width;
            const ratioY = canvas.height / rect.height;
            return {
                x: Math.max(0, Math.min(canvas.width, (evt.clientX - rect.left) * ratioX)),
                y: Math.max(0, Math.min(canvas.height, (evt.clientY - rect.top) * ratioY)),
            };
        }

        img.onload = () => {
            canvas.width = img.width;
            canvas.height = img.height;
            hintEl.textContent = `Active label: "${activeLabel}" — click and drag to draw a box.`;
            redraw();
        };
        img.src = data.imageDataUrl;

        const onMouseDown = (evt) => {
            const pt = getCanvasPoint(evt);
            drawing = true;
            startX = pt.x;
            startY = pt.y;
            currentX = pt.x;
            currentY = pt.y;
        };

        const onMouseMove = (evt) => {
            const pt = getCanvasPoint(evt);
            const origX = Math.round(pt.x / scale);
            const origY = Math.round(pt.y / scale);
            coordsEl.textContent = `Cursor: (${origX}, ${origY}) px`;
            if (!drawing) return;
            currentX = pt.x;
            currentY = pt.y;
            redraw({
                x: Math.min(startX, currentX),
                y: Math.min(startY, currentY),
                w: Math.abs(currentX - startX),
                h: Math.abs(currentY - startY),
            });
        };

        const finishDraw = (evt) => {
            if (!drawing) return;
            drawing = false;
            const pt = getCanvasPoint(evt);
            const x1 = Math.round(Math.min(startX, pt.x) / scale);
            const y1 = Math.round(Math.min(startY, pt.y) / scale);
            const x2 = Math.round(Math.max(startX, pt.x) / scale);
            const y2 = Math.round(Math.max(startY, pt.y) / scale);

            if ((x2 - x1) >= 4 && (y2 - y1) >= 4) {
                setTriggerValue('drawn_box', {
                    x1, y1, x2, y2,
                    label: activeLabel,
                    timestamp: Date.now(),
                });
            } else {
                redraw();
            }
        };

        canvas.addEventListener('mousedown', onMouseDown);
        canvas.addEventListener('mousemove', onMouseMove);
        canvas.addEventListener('mouseup', finishDraw);
        canvas.addEventListener('mouseleave', () => {
            if (drawing) {
                drawing = false;
                redraw();
            }
        });

        return () => {
            canvas.removeEventListener('mousedown', onMouseDown);
            canvas.removeEventListener('mousemove', onMouseMove);
            canvas.removeEventListener('mouseup', finishDraw);
        };
    }
    """

    return st.components.v2.component(
        "bbox_annotator_canvas",
        html=html_code,
        css=css_code,
        js=js_code,
    )
