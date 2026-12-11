"""AI Image Annotation & Quality Assurance System — Streamlit Dashboard."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from src.annotation_evaluator import (
    EVALUATION_METHODOLOGY,
    DatasetEvaluationReport,
    evaluate_annotation_sets,
    evaluate_directories,
    evaluation_report_to_dataframe,
    load_annotations_map_from_coco,
    load_annotations_map_from_dir,
)
from src.annotation_tool import (
    add_bounding_box,
    delete_bounding_box,
    discover_dataset_images,
    get_bbox_canvas_component,
    get_category_color,
    image_to_base64_data_url,
    load_image_annotation,
    render_annotated_image,
    save_image_annotation,
    set_verification_status,
    update_bounding_box,
)
from src.annotation_validator import (
    ValidationConfig,
    ValidationReport,
    validate_dataset,
)
from src.config import (
    ANNOTATIONS_DIR,
    DOCS_DIR,
    IMAGES_DIR,
    METADATA_CSV_PATH,
    PROJECT_ROOT,
    REPORTS_DIR,
    add_category,
    ensure_project_directories,
    load_categories,
)
from src.image_collector import (
    add_uploaded_image,
    collect_images,
    get_dataset_summary,
    load_metadata,
)
from src.image_quality import (
    THRESHOLD_LIMITATIONS,
    QualityThresholds,
    analyze_dataset_quality,
)
from src.report_generator import (
    export_annotated_previews,
    export_annotations_csv,
    export_coco_json,
    generate_qa_markdown_report,
    save_qa_json_report,
)

st.set_page_config(
    page_title="AI Image Annotation & QA System",
    page_icon="🔍",
    layout="wide",
)

ensure_project_directories()

# Register the interactive HTML5 canvas component once at module scope
bbox_canvas = get_bbox_canvas_component()


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _render_bar_chart(counts: Dict[str, int], title: str, ylabel: str, color: str = "#3b82f6") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    if counts:
        labels = list(counts.keys())
        values = list(counts.values())
        bars = ax.bar(labels, values, color=color, edgecolor="#1e293b", alpha=0.9)
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.tick_params(axis="x", rotation=25)
    else:
        ax.text(0.5, 0.5, "No data available yet", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


def page_dataset_overview() -> None:
    st.header("1. Dataset Overview & Legal Image Collection")

    summary = get_dataset_summary()
    records = discover_dataset_images()
    annotated_count = sum(1 for r in records if r.box_count > 0)
    verified_count = sum(1 for r in records if r.verified)
    total_boxes = sum(r.box_count for r in records)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Images on Disk", summary["total_images_on_disk"])
    c2.metric("Metadata Records", summary["total_metadata_records"])
    c3.metric("Annotated Images", annotated_count)
    c4.metric("Verified Images", verified_count)
    c5.metric("Total Bounding Boxes", total_boxes)

    st.divider()
    col_left, col_right = st.columns(2)
    with col_left:
        fig_cat = _render_bar_chart(
            summary["category_counts"],
            "Images per Category",
            "Image Count",
            color="#2563eb",
        )
        st.pyplot(fig_cat, clear_figure=True)
    with col_right:
        fig_lic = _render_bar_chart(
            summary["license_counts"],
            "License Distribution",
            "Image Count",
            color="#10b981",
        )
        st.pyplot(fig_lic, clear_figure=True)

    st.divider()
    tab_collect, tab_upload, tab_categories, tab_meta = st.tabs(
        [
            "Collect Legal Images (API)",
            "Upload Own Photographs",
            "Manage Categories",
            "Metadata Table",
        ]
    )

    categories = load_categories()

    with tab_collect:
        st.subheader("Collect Legally Reusable Images")
        st.caption(
            "Only images with verified open licenses (CC0, Public Domain, CC BY, CC BY-SA, or "
            "official Pexels API) are downloaded. Duplicate URLs and SHA-256 hashes are automatically skipped."
        )
        with st.form("collect_form"):
            fc1, fc2, fc3 = st.columns(3)
            source = fc1.selectbox(
                "Source",
                ["Wikimedia Commons", "Google Open Images", "Smithsonian Open Access", "Pexels"],
            )
            category = fc2.selectbox("Target Category", categories)
            limit = fc3.number_input("Max Images to Download", min_value=1, max_value=30, value=5)

            fc4, fc5 = st.columns(2)
            custom_query = fc4.text_input(
                "Optional Search Query Override",
                placeholder=f"Defaults to '{category}'",
            )
            api_key_input = fc5.text_input(
                "Optional API Key (Pexels / Smithsonian)",
                type="password",
                help="Leave blank if set via PEXELS_API_KEY or SMITHSONIAN_API_KEY in .env.",
            )
            allow_cc_by_sa = st.checkbox("Allow CC BY-SA licenses (with attribution)", value=True)
            submitted = st.form_submit_button("Start Legal Collection", type="primary")

        if submitted:
            with st.spinner(f"Querying {source} for '{custom_query or category}'..."):
                report = collect_images(
                    source=source,
                    category=category,
                    limit=int(limit),
                    search_query=custom_query.strip() or None,
                    allow_cc_by_sa=allow_cc_by_sa,
                    api_key=api_key_input.strip() or None,
                )
            st.success(
                f"Downloaded {report.downloaded} image(s) into `{category}`. "
                f"Skipped: {report.skipped_license} license, "
                f"{report.skipped_duplicate} duplicate, {report.skipped_error} error."
            )
            for msg in report.messages:
                st.info(msg)
            if report.downloaded_files:
                st.write("Downloaded files:", report.downloaded_files)

    with tab_upload:
        st.subheader("Upload Your Own Photographs")
        with st.form("upload_form"):
            uploaded_files = st.file_uploader(
                "Select image files (JPG, PNG, WEBP, BMP)",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                accept_multiple_files=True,
            )
            uc1, uc2, uc3 = st.columns(3)
            up_category = uc1.selectbox("Category", categories, key="upload_cat")
            up_creator = uc2.text_input("Creator / Photographer", value="Dataset Owner")
            up_license = uc3.selectbox(
                "License",
                ["CC0 1.0", "Owner Permission", "CC BY 4.0"],
            )
            up_submit = st.form_submit_button("Add Uploaded Images", type="primary")

        if up_submit:
            if not uploaded_files:
                st.warning("Please select at least one image to upload.")
            else:
                lic_url = (
                    "https://creativecommons.org/publicdomain/zero/1.0/"
                    if up_license == "CC0 1.0"
                    else ("https://creativecommons.org/licenses/by/4.0/" if up_license == "CC BY 4.0" else "")
                )
                saved_count = 0
                for f in uploaded_files:
                    ok, msg, _ = add_uploaded_image(
                        image_bytes=f.getvalue(),
                        original_filename=f.name,
                        category=up_category,
                        creator=up_creator,
                        license_name=up_license,
                        license_url=lic_url,
                    )
                    if ok:
                        saved_count += 1
                    else:
                        st.warning(f"{f.name}: {msg}")
                if saved_count:
                    st.success(f"Added {saved_count} uploaded image(s) to `{up_category}`.")

    with tab_categories:
        st.subheader("Dataset Categories")
        st.write("Current categories:", ", ".join(f"`{c}`" for c in categories))
        with st.form("add_category_form"):
            new_cat = st.text_input("New Category Name", placeholder="e.g., Laptop or Lamp")
            cat_btn = st.form_submit_button("Add Category")
        if cat_btn:
            try:
                updated_cats = add_category(new_cat)
                st.success(f"Added category `{new_cat.strip()}`. Total categories: {len(updated_cats)}.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    with tab_meta:
        st.subheader("Dataset Metadata (`dataset/metadata.csv`)")
        meta_df = load_metadata()
        if meta_df.empty:
            st.info("No metadata records yet. Collect or upload images to populate `metadata.csv`.")
        else:
            st.dataframe(meta_df, width="stretch")


def page_image_gallery() -> None:
    st.header("2. Image Gallery")
    records = discover_dataset_images()
    if not records:
        st.info("No images found in `dataset/images/`. Use Dataset Overview to collect or upload images.")
        return

    meta_df = load_metadata()
    meta_by_rel = {row["relative_path"]: row for _, row in meta_df.iterrows()} if not meta_df.empty else {}

    categories = ["All"] + load_categories()
    f1, f2, f3, f4 = st.columns(4)
    sel_cat = f1.selectbox("Filter by Category", categories)
    sel_status = f2.selectbox("Annotation Status", ["All", "unannotated", "annotated", "verified"])
    show_boxes = f3.checkbox("Overlay Bounding Boxes", value=True)
    cols_per_row = int(f4.slider("Columns", min_value=2, max_value=5, value=3))

    filtered = [
        r
        for r in records
        if (sel_cat == "All" or r.category == sel_cat)
        and (sel_status == "All" or r.status == sel_status)
    ]

    st.caption(f"Showing {len(filtered)} of {len(records)} images.")
    if not filtered:
        return

    all_cats = load_categories()
    for start in range(0, len(filtered), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, rec in zip(cols, filtered[start : start + cols_per_row]):
            with col:
                if show_boxes and rec.box_count > 0:
                    ann_data = load_image_annotation(rec.relative_path, rec.absolute_path)
                    img_disp = render_annotated_image(rec.absolute_path, ann_data["annotations"], categories=all_cats)
                else:
                    with Image.open(rec.absolute_path) as im:
                        img_disp = im.convert("RGB")

                st.image(img_disp, width="stretch")
                meta = meta_by_rel.get(rec.relative_path, {})
                lic = meta.get("license_name", "Unspecified")
                creator = meta.get("creator", "Unknown")
                st.markdown(
                    f"**{rec.filename}**  \n"
                    f"Category: `{rec.category}` | Status: `{rec.status}` ({rec.box_count} boxes)  \n"
                    f"License: `{lic}` | Creator: {creator}"
                )


def page_annotation_workspace() -> None:
    st.header("3. Manual Annotation Workspace")
    records = discover_dataset_images()
    if not records:
        st.info("No images available to annotate yet. Collect or upload images first.")
        return

    categories = load_categories()
    filter_col1, filter_col2 = st.columns([2, 3])
    status_filter = filter_col1.selectbox(
        "Filter Images",
        ["All", "unannotated", "annotated", "verified"],
        key="ws_status_filter",
    )
    filtered = [r for r in records if status_filter == "All" or r.status == status_filter]
    if not filtered:
        st.warning("No images match the current filter.")
        return

    rel_paths = [r.relative_path for r in filtered]
    if "ws_selected_rel" not in st.session_state or st.session_state["ws_selected_rel"] not in rel_paths:
        st.session_state["ws_selected_rel"] = rel_paths[0]

    nav1, nav2, nav3 = st.columns([1, 4, 1])
    current_idx = rel_paths.index(st.session_state["ws_selected_rel"])
    if nav1.button("⬅ Previous", disabled=(current_idx <= 0)):
        st.session_state["ws_selected_rel"] = rel_paths[current_idx - 1]
        st.rerun()
    selected_rel = nav2.selectbox(
        "Select Image",
        rel_paths,
        index=current_idx,
        format_func=lambda rp: next(
            (f"[{r.category}] {r.filename} — {r.status} ({r.box_count} boxes)" for r in filtered if r.relative_path == rp),
            rp,
        ),
    )
    if selected_rel != st.session_state["ws_selected_rel"]:
        st.session_state["ws_selected_rel"] = selected_rel
        st.rerun()
    if nav3.button("Next ➡", disabled=(current_idx >= len(rel_paths) - 1)):
        st.session_state["ws_selected_rel"] = rel_paths[current_idx + 1]
        st.rerun()

    selected_record = next(r for r in filtered if r.relative_path == st.session_state["ws_selected_rel"])

    # Load annotation state into session_state keyed by image path
    state_key = f"ann_draft::{selected_record.relative_path}"
    if state_key not in st.session_state:
        st.session_state[state_key] = load_image_annotation(
            selected_record.relative_path,
            selected_record.absolute_path,
        )

    ann_data: Dict[str, Any] = st.session_state[state_key]
    img_w = int(ann_data.get("image_width") or 0)
    img_h = int(ann_data.get("image_height") or 0)

    ws_left, ws_right = st.columns([3, 2])

    with ws_left:
        default_cat_idx = categories.index(selected_record.category) if selected_record.category in categories else 0
        active_label = st.selectbox("Active Label for New Bounding Boxes", categories, index=default_cat_idx)

        data_url, orig_w, orig_h, scale = image_to_base64_data_url(selected_record.absolute_path)
        if img_w != orig_w or img_h != orig_h:
            ann_data["image_width"] = orig_w
            ann_data["image_height"] = orig_h
            img_w, img_h = orig_w, orig_h

        color_map = {cat: _rgb_to_hex(get_category_color(cat, categories)) for cat in categories}
        canvas_result = bbox_canvas(
            key=f"canvas_{selected_record.relative_path}",
            data={
                "imageDataUrl": data_url,
                "scale": scale,
                "boxes": ann_data.get("annotations", []),
                "activeLabel": active_label,
                "colors": color_map,
            },
            on_drawn_box_change=lambda: None,
        )

        drawn = getattr(canvas_result, "drawn_box", None)
        if isinstance(drawn, dict):
            event_ts = drawn.get("timestamp")
            last_ts_key = f"last_drawn_ts::{selected_record.relative_path}"
            if event_ts and st.session_state.get(last_ts_key) != event_ts:
                st.session_state[last_ts_key] = event_ts
                ann_data = add_bounding_box(
                    ann_data,
                    label=str(drawn.get("label", active_label)),
                    x1=float(drawn["x1"]),
                    y1=float(drawn["y1"]),
                    x2=float(drawn["x2"]),
                    y2=float(drawn["y2"]),
                )
                st.session_state[state_key] = ann_data
                st.rerun()

        with st.expander("Manual Numeric Bounding Box Entry (Optional)"):
            with st.form(f"manual_box_{selected_record.relative_path}"):
                mc1, mc2, mc3, mc4 = st.columns(4)
                mx1 = mc1.number_input("x_min", min_value=0, max_value=max(1, img_w), value=10)
                my1 = mc2.number_input("y_min", min_value=0, max_value=max(1, img_h), value=10)
                mx2 = mc3.number_input("x_max", min_value=1, max_value=max(2, img_w), value=min(img_w, 150))
                my2 = mc4.number_input("y_max", min_value=1, max_value=max(2, img_h), value=min(img_h, 150))
                m_lbl = st.selectbox("Box Label", categories, index=default_cat_idx)
                if st.form_submit_button("Add Box Manually"):
                    ann_data = add_bounding_box(ann_data, m_lbl, mx1, my1, mx2, my2)
                    st.session_state[state_key] = ann_data
                    st.rerun()

    with ws_right:
        st.subheader("Image Details & Actions")
        st.write(
            f"**File:** `{selected_record.filename}`  \n"
            f"**Dimensions:** `{img_w} x {img_h}` px  \n"
            f"**Status:** `{ann_data.get('status', 'unannotated')}` | "
            f"**Verified:** `{bool(ann_data.get('verified', False))}`"
        )

        act1, act2, act3 = st.columns(3)
        if act1.button("💾 Save Annotations", type="primary", width="stretch"):
            saved_path = save_image_annotation(ann_data)
            st.session_state[state_key] = load_image_annotation(
                selected_record.relative_path,
                selected_record.absolute_path,
            )
            st.success(f"Saved to `{saved_path.name}`.")

        if act2.button("🔄 Reload Saved", width="stretch"):
            st.session_state[state_key] = load_image_annotation(
                selected_record.relative_path,
                selected_record.absolute_path,
            )
            st.rerun()

        if act3.button("✅ Verify & Save", width="stretch"):
            ann_data = set_verification_status(ann_data, verified=True, reviewer="Human Reviewer")
            save_image_annotation(ann_data)
            st.session_state[state_key] = load_image_annotation(
                selected_record.relative_path,
                selected_record.absolute_path,
            )
            st.success("Marked as verified and saved.")

        if ann_data.get("verified"):
            if st.button("Unmark Verified"):
                ann_data = set_verification_status(ann_data, verified=False)
                save_image_annotation(ann_data)
                st.session_state[state_key] = ann_data
                st.rerun()

        st.divider()
        st.subheader(f"Bounding Boxes ({len(ann_data.get('annotations', []))})")
        boxes = ann_data.get("annotations", [])
        if not boxes:
            st.info("No bounding boxes yet. Click and drag on the image to draw one.")
        else:
            for idx, box in enumerate(boxes):
                bx1, by1, bx2, by2 = [float(v) for v in box["bbox"]]
                with st.expander(f"Box #{idx + 1}: {box['label']} [{bx1:.0f}, {by1:.0f}, {bx2:.0f}, {by2:.0f}]"):
                    new_lbl = st.selectbox(
                        "Label",
                        categories,
                        index=categories.index(box["label"]) if box["label"] in categories else 0,
                        key=f"edit_lbl_{selected_record.relative_path}_{idx}",
                    )
                    ec1, ec2, ec3, ec4 = st.columns(4)
                    nx1 = ec1.number_input("x1", value=float(bx1), key=f"ex1_{selected_record.relative_path}_{idx}")
                    ny1 = ec2.number_input("y1", value=float(by1), key=f"ey1_{selected_record.relative_path}_{idx}")
                    nx2 = ec3.number_input("x2", value=float(bx2), key=f"ex2_{selected_record.relative_path}_{idx}")
                    ny2 = ec4.number_input("y2", value=float(by2), key=f"ey2_{selected_record.relative_path}_{idx}")

                    bc1, bc2 = st.columns(2)
                    if bc1.button("Update Box", key=f"upd_{selected_record.relative_path}_{idx}"):
                        ann_data = update_bounding_box(ann_data, idx, new_lbl, nx1, ny1, nx2, ny2)
                        st.session_state[state_key] = ann_data
                        st.rerun()
                    if bc2.button("🗑 Delete Box", key=f"del_{selected_record.relative_path}_{idx}"):
                        ann_data = delete_bounding_box(ann_data, idx)
                        st.session_state[state_key] = ann_data
                        st.rerun()


def page_quality_assurance() -> None:
    st.header("4. Annotation Quality Assurance (Validation Engine)")

    with st.expander("Validation Threshold Settings", expanded=False):
        vc1, vc2, vc3, vc4 = st.columns(4)
        min_w = vc1.number_input("Min Box Width (px)", min_value=1.0, value=10.0)
        min_h = vc2.number_input("Min Box Height (px)", min_value=1.0, value=10.0)
        min_area = vc3.number_input("Min Box Area (px²)", min_value=1.0, value=100.0)
        dup_iou = vc4.slider("Duplicate IoU Threshold", min_value=0.5, max_value=1.0, value=0.95, step=0.01)

    cfg = ValidationConfig(
        min_box_width_px=float(min_w),
        min_box_height_px=float(min_h),
        min_box_area_px=float(min_area),
        duplicate_iou_threshold=float(dup_iou),
    )

    if st.button("Run Annotation Validation", type="primary") or "last_validation_report" not in st.session_state:
        st.session_state["last_validation_report"] = validate_dataset(config=cfg)

    report: ValidationReport = st.session_state["last_validation_report"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Files Checked", report.total_images)
    m2.metric("Total Annotations", report.total_annotations)
    m3.metric("Valid Annotations", report.valid_annotations)
    m4.metric("Invalid Annotations", report.invalid_annotations)
    m5.metric("Pass Percentage", f"{report.validation_pass_percentage:.1f}%")

    if report.error_type_counts:
        fig_err = _render_bar_chart(
            report.error_type_counts,
            "Validation Errors by Type",
            "Error Count",
            color="#ef4444",
        )
        st.pyplot(fig_err, clear_figure=True)

    st.subheader("Detected Validation Issues")
    if not report.issues:
        st.success("All checked annotation files passed validation with zero errors!")
        return

    issues_df = pd.DataFrame([issue.to_dict() for issue in report.issues])
    st.dataframe(issues_df, width="stretch")

    st.divider()
    st.subheader("Inspect & Correct Individual Errors")
    issue_idx = st.selectbox(
        "Select Error to Inspect",
        range(len(report.issues)),
        format_func=lambda i: (
            f"[{report.issues[i].error_type}] {report.issues[i].annotation_file} — {report.issues[i].message}"
        ),
    )
    selected_issue = report.issues[issue_idx]
    ann_path = ANNOTATIONS_DIR / selected_issue.annotation_file

    col_preview, col_fix = st.columns(2)
    with col_preview:
        img_rel = selected_issue.relative_image_path
        img_abs = PROJECT_ROOT / img_rel if img_rel else None
        if img_abs and img_abs.exists() and ann_path.exists():
            try:
                data = json.loads(ann_path.read_text(encoding="utf-8"))
                rendered = render_annotated_image(
                    img_abs,
                    data.get("annotations", []),
                    highlight_index=selected_issue.box_index,
                )
                st.image(rendered, caption=f"Preview: {img_rel}", width="stretch")
            except Exception as exc:
                st.warning(f"Could not render preview: {exc}")
        else:
            st.warning("Image file is missing or unreadable for preview.")

    with col_fix:
        st.error(f"**{selected_issue.error_type}**: {selected_issue.message}")
        if ann_path.exists():
            try:
                ann_data = json.loads(ann_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                st.warning("Annotation file has invalid JSON syntax and must be repaired or replaced.")
                return

            if selected_issue.error_type == "Incorrect Image Dimensions" and img_abs and img_abs.exists():
                with Image.open(img_abs) as im:
                    actual_w, actual_h = im.width, im.height
                if st.button(f"Sync Recorded Dimensions to {actual_w}x{actual_h}"):
                    ann_data["image_width"] = actual_w
                    ann_data["image_height"] = actual_h
                    save_image_annotation(ann_data)
                    st.session_state["last_validation_report"] = validate_dataset(config=cfg)
                    st.rerun()

            if selected_issue.box_index is not None and isinstance(ann_data.get("annotations"), list):
                b_idx = selected_issue.box_index
                if 0 <= b_idx < len(ann_data["annotations"]):
                    box = ann_data["annotations"][b_idx]
                    cats = load_categories()
                    cur_lbl = str(box.get("label", ""))
                    lbl_idx = cats.index(cur_lbl) if cur_lbl in cats else 0
                    fix_lbl = st.selectbox("Corrected Label", cats, index=lbl_idx, key="qa_fix_lbl")

                    coords = box.get("bbox", [0, 0, 0, 0])
                    if len(coords) != 4:
                        coords = [0, 0, 10, 10]
                    fc1, fc2, fc3, fc4 = st.columns(4)
                    fx1 = fc1.number_input("x1", value=float(coords[0]), key="qa_fx1")
                    fy1 = fc2.number_input("y1", value=float(coords[1]), key="qa_fy1")
                    fx2 = fc3.number_input("x2", value=float(coords[2]), key="qa_fx2")
                    fy2 = fc4.number_input("y2", value=float(coords[3]), key="qa_fy2")

                    b1, b2 = st.columns(2)
                    if b1.button("Save Box Correction", type="primary"):
                        ann_data = update_bounding_box(ann_data, b_idx, fix_lbl, fx1, fy1, fx2, fy2)
                        save_image_annotation(ann_data)
                        st.session_state["last_validation_report"] = validate_dataset(config=cfg)
                        st.rerun()
                    if b2.button("Delete Invalid Box"):
                        ann_data = delete_bounding_box(ann_data, b_idx)
                        save_image_annotation(ann_data)
                        st.session_state["last_validation_report"] = validate_dataset(config=cfg)
                        st.rerun()


def page_image_quality() -> None:
    st.header("5. Image Quality Assessment (OpenCV)")

    with st.expander("Configurable Quality Thresholds", expanded=True):
        q1, q2, q3 = st.columns(3)
        min_bright = q1.slider("Min Mean Brightness", 0.0, 120.0, 45.0)
        max_bright = q2.slider("Max Mean Brightness", 140.0, 255.0, 215.0)
        min_sharp = q3.slider("Min Sharpness (Laplacian Var)", 5.0, 300.0, 80.0)

        q4, q5, q6 = st.columns(3)
        min_w = q4.number_input("Min Width (px)", min_value=32, value=320)
        min_h = q5.number_input("Min Height (px)", min_value=32, value=240)
        min_contrast = q6.slider("Min Contrast (Intensity Std)", 5.0, 80.0, 25.0)

    thresholds = QualityThresholds(
        min_brightness=float(min_bright),
        max_brightness=float(max_bright),
        min_sharpness_laplacian=float(min_sharp),
        min_width=int(min_w),
        min_height=int(min_h),
        min_contrast_std=float(min_contrast),
    )

    results, df, summary = analyze_dataset_quality(thresholds=thresholds)
    st.session_state["last_quality_results"] = results

    if summary["total_analyzed"] == 0:
        st.info("No images found in `dataset/images/` to analyze.")
        return

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Analyzed", summary["total_analyzed"])
    c2.metric("Passed", summary["passed_count"])
    c3.metric("Flagged", summary["flagged_count"])
    c4.metric("Too Dark / Bright", f"{summary['too_dark_count']} / {summary['too_bright_count']}")
    c5.metric("Blurry", summary["blurry_count"])
    c6.metric("Low Res / Contrast", f"{summary['low_resolution_count']} / {summary['low_contrast_count']}")

    ch1, ch2 = st.columns(2)
    with ch1:
        flag_counts = {
            "Too Dark": summary["too_dark_count"],
            "Too Bright": summary["too_bright_count"],
            "Blurry": summary["blurry_count"],
            "Low Res": summary["low_resolution_count"],
            "Low Contrast": summary["low_contrast_count"],
        }
        st.pyplot(
            _render_bar_chart(flag_counts, "Image Quality Flags", "Image Count", color="#f59e0b"),
            clear_figure=True,
        )
    with ch2:
        fig_sc, ax = plt.subplots(figsize=(6.5, 3.6))
        passed_df = df[df["quality_status"] == "Pass"]
        flagged_df = df[df["quality_status"] == "Flagged"]
        if not passed_df.empty:
            ax.scatter(passed_df["mean_brightness"], passed_df["laplacian_variance"], label="Pass", alpha=0.8, color="#10b981")
        if not flagged_df.empty:
            ax.scatter(flagged_df["mean_brightness"], flagged_df["laplacian_variance"], label="Flagged", alpha=0.8, color="#ef4444")
        ax.set_title("Brightness vs. Sharpness (Laplacian Variance)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Brightness (0–255)")
        ax.set_ylabel("Laplacian Variance")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.3)
        fig_sc.tight_layout()
        st.pyplot(fig_sc, clear_figure=True)

    only_flagged = st.checkbox("Show Flagged Images Only", value=False)
    display_df = df[df["quality_status"] == "Flagged"] if only_flagged else df
    st.dataframe(display_df, width="stretch")

    if not display_df.empty:
        sel_rel = st.selectbox("Inspect Image Metrics", display_df["relative_path"].tolist())
        row = df[df["relative_path"] == sel_rel].iloc[0]
        ic1, ic2 = st.columns([1, 2])
        with ic1:
            st.image(str(PROJECT_ROOT / sel_rel), width="stretch")
        with ic2:
            st.json(row.to_dict())

    with st.expander("Threshold Limitations & Interpretation Guide"):
        st.markdown(THRESHOLD_LIMITATIONS)


def _draw_gt_vs_candidate(
    image_path: Path,
    gt_boxes: List[Dict[str, Any]],
    pred_boxes: List[Dict[str, Any]],
) -> Image.Image:
    """Render Ground Truth (green) and Candidate (orange) boxes on an image."""
    with Image.open(image_path) as src:
        canvas = src.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for b in gt_boxes:
        x1, y1, x2, y2 = [float(v) for v in b["bbox"]]
        draw.rectangle([x1, y1, x2, y2], outline=(16, 185, 129), width=3)
        draw.text((x1 + 3, max(0, y1 - 12)), f"GT: {b.get('label', '')}", fill=(16, 185, 129))
    for b in pred_boxes:
        x1, y1, x2, y2 = [float(v) for v in b["bbox"]]
        draw.rectangle([x1, y1, x2, y2], outline=(249, 115, 22), width=2)
        draw.text((x1 + 3, min(canvas.height - 12, y2 + 2)), f"Cand: {b.get('label', '')}", fill=(249, 115, 22))
    return canvas


def page_annotation_evaluation() -> None:
    st.header("6. Annotation Evaluation (Ground Truth vs. Candidate Set)")

    with st.expander("Evaluation Methodology", expanded=False):
        st.markdown(EVALUATION_METHODOLOGY)

    st.info(
        "This module compares **human-verified ground truth** against an **independent candidate annotation set** "
        "(for example, a second annotator's JSON directory or an external COCO JSON file). "
        "Comparing a dataset against itself is blocked."
    )

    col_gt, col_cand = st.columns(2)
    with col_gt:
        st.subheader("Ground Truth Source")
        gt_mode = st.radio(
            "Select Ground Truth",
            ["Verified Workspace Annotations", "Upload Ground Truth COCO JSON"],
            key="eval_gt_mode",
        )
        gt_map: Dict[str, List[Dict[str, Any]]] = {}
        if gt_mode == "Verified Workspace Annotations":
            gt_map = load_annotations_map_from_dir(ANNOTATIONS_DIR, verified_only=True)
            st.write(f"Verified images loaded: **{len(gt_map)}**")
        else:
            gt_file = st.file_uploader("Upload Ground Truth COCO JSON", type=["json"], key="gt_coco_up")
            if gt_file is not None:
                gt_map = load_annotations_map_from_coco(json.loads(gt_file.getvalue().decode("utf-8")))
                st.write(f"COCO images loaded: **{len(gt_map)}**")

    with col_cand:
        st.subheader("Candidate Annotation Set")
        cand_mode = st.radio(
            "Select Candidate Source",
            ["Upload Candidate COCO JSON", "Upload Candidate Per-Image JSON(s)", "Candidate Folder Path"],
            key="eval_cand_mode",
        )
        cand_map: Dict[str, List[Dict[str, Any]]] = {}
        cand_dir_path: Optional[Path] = None

        if cand_mode == "Upload Candidate COCO JSON":
            cand_file = st.file_uploader("Upload Candidate COCO JSON", type=["json"], key="cand_coco_up")
            if cand_file is not None:
                cand_map = load_annotations_map_from_coco(json.loads(cand_file.getvalue().decode("utf-8")))
                st.write(f"Candidate images loaded: **{len(cand_map)}**")
        elif cand_mode == "Upload Candidate Per-Image JSON(s)":
            cand_files = st.file_uploader(
                "Upload Candidate Annotation JSON files",
                type=["json"],
                accept_multiple_files=True,
                key="cand_jsons_up",
            )
            for cf in cand_files or []:
                data = json.loads(cf.getvalue().decode("utf-8"))
                key = str(data.get("relative_path") or data.get("image_filename") or Path(cf.name).stem)
                cand_map[key] = data.get("annotations", [])
            if cand_files:
                st.write(f"Candidate files loaded: **{len(cand_map)}**")
        else:
            dir_str = st.text_input(
                "Candidate Annotation Directory Path",
                placeholder="e.g., examples/candidate_annotations",
            )
            if dir_str.strip():
                cand_dir_path = Path(dir_str.strip())
                if not cand_dir_path.is_absolute():
                    cand_dir_path = PROJECT_ROOT / cand_dir_path

    iou_thresh = st.slider("IoU Matching Threshold", min_value=0.10, max_value=0.95, value=0.50, step=0.05)

    if st.button("Run Evaluation", type="primary"):
        try:
            if cand_mode == "Candidate Folder Path":
                if cand_dir_path is None or not cand_dir_path.exists():
                    st.error("Please provide an existing candidate directory path.")
                    return
                if gt_mode != "Verified Workspace Annotations":
                    cand_map = load_annotations_map_from_dir(cand_dir_path, verified_only=False)
                    eval_report = evaluate_annotation_sets(gt_map, cand_map, iou_threshold=float(iou_thresh))
                else:
                    eval_report = evaluate_directories(
                        ANNOTATIONS_DIR,
                        cand_dir_path,
                        iou_threshold=float(iou_thresh),
                        verified_only_gt=True,
                    )
            else:
                if not cand_map:
                    st.error("Please supply a candidate annotation set to evaluate.")
                    return
                eval_report = evaluate_annotation_sets(gt_map, cand_map, iou_threshold=float(iou_thresh))

            st.session_state["last_evaluation_report"] = eval_report
            st.session_state["last_eval_gt_map"] = gt_map
            st.session_state["last_eval_cand_map"] = cand_map if cand_map else load_annotations_map_from_dir(cand_dir_path)  # type: ignore[arg-type]
        except ValueError as exc:
            st.error(str(exc))
            return

    eval_report: Optional[DatasetEvaluationReport] = st.session_state.get("last_evaluation_report")
    if eval_report is None:
        return

    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("Precision", f"{eval_report.precision:.3f}")
    e2.metric("Recall", f"{eval_report.recall:.3f}")
    e3.metric("F1 Score", f"{eval_report.f1_score:.3f}")
    e4.metric("Mean IoU", f"{eval_report.mean_iou:.3f}")
    e5.metric("Label Agreement", f"{eval_report.class_label_agreement * 100:.1f}%")

    c1, c2, c3 = st.columns(3)
    c1.metric("True Positives (TP)", eval_report.true_positives)
    c2.metric("False Positives (FP)", eval_report.false_positives)
    c3.metric("False Negatives (FN)", eval_report.false_negatives)

    if eval_report.per_class_metrics:
        st.subheader("Per-Category Evaluation Metrics")
        st.dataframe(pd.DataFrame(eval_report.per_class_metrics), width="stretch")

    st.subheader("Per-Image Breakdown")
    img_eval_df = evaluation_report_to_dataframe(eval_report)
    st.dataframe(img_eval_df, width="stretch")

    if eval_report.per_image_summaries:
        sel_img = st.selectbox(
            "Inspect Image Matches (Green = Ground Truth, Orange = Candidate)",
            [s.image_key for s in eval_report.per_image_summaries],
        )
        img_abs = PROJECT_ROOT / sel_img
        if img_abs.exists():
            gt_boxes = st.session_state.get("last_eval_gt_map", {}).get(sel_img, [])
            cand_boxes = st.session_state.get("last_eval_cand_map", {}).get(sel_img, [])
            st.image(_draw_gt_vs_candidate(img_abs, gt_boxes, cand_boxes), width="stretch")


def page_reports_and_export() -> None:
    st.header("7. Reports & Dataset Export")
    st.caption("All exports preserve source, creator attribution, and open-license metadata.")

    verified_only = st.checkbox("Export verified annotations only", value=False)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Annotation & Metadata Exports")
        coco_payload = export_coco_json(verified_only=verified_only)
        coco_bytes = json.dumps(coco_payload, indent=2).encode("utf-8")
        st.download_button(
            "Download COCO JSON",
            data=coco_bytes,
            file_name="annotations_coco.json",
            mime="application/json",
            width="stretch",
        )

        csv_df = export_annotations_csv(verified_only=verified_only)
        st.download_button(
            "Download Annotations CSV (with Licenses)",
            data=csv_df.to_csv(index=False).encode("utf-8"),
            file_name="annotations_with_licenses.csv",
            mime="text/csv",
            width="stretch",
        )

        meta_df = load_metadata()
        st.download_button(
            "Download Dataset Metadata (`metadata.csv`)",
            data=meta_df.to_csv(index=False).encode("utf-8"),
            file_name="metadata.csv",
            mime="text/csv",
            width="stretch",
        )

        if st.button("Generate Annotated Previews & License ZIP", width="stretch"):
            saved_paths, zip_bytes = export_annotated_previews()
            st.session_state["previews_zip"] = zip_bytes
            st.success(f"Rendered {len(saved_paths)} annotated preview(s) to `{REPORTS_DIR / 'annotated_previews'}`.")

        if "previews_zip" in st.session_state:
            st.download_button(
                "Download Annotated Previews ZIP",
                data=st.session_state["previews_zip"],
                file_name="annotated_previews_with_licenses.zip",
                mime="application/zip",
                width="stretch",
            )

    with col2:
        st.subheader("Quality Assurance Reports")
        val_report: ValidationReport = st.session_state.get("last_validation_report") or validate_dataset()
        if "last_quality_results" in st.session_state:
            qual_results = st.session_state["last_quality_results"]
        else:
            qual_results, _, _ = analyze_dataset_quality()
        eval_report: Optional[DatasetEvaluationReport] = st.session_state.get("last_evaluation_report")

        md_report = generate_qa_markdown_report(
            validation_report=val_report,
            quality_results=qual_results,
            evaluation_report=eval_report,
            output_path=REPORTS_DIR / "qa_report.md",
        )
        json_report = save_qa_json_report(
            validation_report=val_report,
            quality_results=qual_results,
            evaluation_report=eval_report,
            output_path=REPORTS_DIR / "qa_report.json",
        )

        st.download_button(
            "Download QA Report (Markdown)",
            data=md_report.encode("utf-8"),
            file_name="qa_report.md",
            mime="text/markdown",
            width="stretch",
        )
        st.download_button(
            "Download QA Report (JSON)",
            data=json.dumps(json_report, indent=2).encode("utf-8"),
            file_name="qa_report.json",
            mime="application/json",
            width="stretch",
        )

        with st.expander("Preview QA Markdown Report"):
            st.markdown(md_report)


def main() -> None:
    st.sidebar.title("AI Annotation & QA")
    st.sidebar.caption("Portfolio Computer Vision Platform")

    pages = {
        "1. Dataset Overview": page_dataset_overview,
        "2. Image Gallery": page_image_gallery,
        "3. Annotation Workspace": page_annotation_workspace,
        "4. Quality Assurance": page_quality_assurance,
        "5. Image Quality Analysis": page_image_quality,
        "6. Annotation Evaluation": page_annotation_evaluation,
        "7. Reports and Export": page_reports_and_export,
    }
    choice = st.sidebar.radio("Navigation", list(pages.keys()))

    st.sidebar.divider()
    guidelines_path = DOCS_DIR / "annotation_guidelines.md"
    if guidelines_path.exists():
        with st.sidebar.expander("Annotation Guidelines"):
            st.markdown(guidelines_path.read_text(encoding="utf-8")[:1500] + "\n\n_See `docs/annotation_guidelines.md` for full guide._")

    pages[choice]()


if __name__ == "__main__":
    main()
