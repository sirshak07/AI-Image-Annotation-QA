# AI Image Annotation & Quality Assurance System

A modular Python & Streamlit computer vision platform for **legally compliant image dataset collection**, **interactive bounding-box annotation**, **automated annotation validation**, **OpenCV image quality assessment**, **ground-truth evaluation (IoU, precision, recall)**, and **COCO / CSV / QA reporting**.

Built as a clean, beginner-friendly portfolio project demonstrating practical **AI Data Annotation**, **AI Evaluator**, and **Data Quality Assurance (QA)** engineering skills—with no external paid AI APIs required.

---

## Main Features

1. **Legal Image Dataset Collection (`src/image_collector.py`)**
   - Queries official public APIs/metadata from **Wikimedia Commons**, **Smithsonian Open Access**, **Google Open Images**, and **Pexels**.
   - Enforces strict per-image license checks: prioritizes **CC0** and **Public Domain**, preserves attribution and license URLs for **CC BY** / **CC BY-SA**, and rejects restrictive (`NC`, `ND`, `All Rights Reserved`, or unverifiable) licenses.
   - Deduplicates by original URL and SHA-256 content hash, validates image bytes with Pillow, organizes files into `dataset/images/<category>/`, and logs provenance in `dataset/metadata.csv`.
   - Supports user photograph uploads and custom category creation.

2. **Interactive Bounding-Box Annotation (`src/annotation_tool.py`)**
   - Built-in HTML5 interactive canvas inside Streamlit (`st.components.v2.component`) for click-and-drag bounding-box drawing.
   - Supports multi-object labeling per image, editing coordinates/labels, deleting boxes, reloading saved annotations, and marking images as **reviewed / verified**.
   - Persists per-image JSON annotations under `dataset/annotations/`.

3. **Annotation Quality Assurance Engine (`src/annotation_validator.py`)**
   - Validates every annotation file against 10 QA rules:
     - Missing labels
     - Invalid category names
     - Bounding boxes outside image boundaries
     - Negative coordinates
     - Zero-area / inverted bounding boxes
     - Duplicate bounding boxes (via IoU threshold)
     - Extremely small bounding boxes
     - Missing or unreadable image files
     - Mismatched image dimensions
     - Invalid JSON / annotation schema
   - Generates pass-rate statistics and lets reviewers inspect and fix individual errors inline.

4. **Image Quality Assessment (`src/image_quality.py`)**
   - Uses OpenCV to measure:
     - Average brightness (mean grayscale intensity)
     - Brightness variation / RMS contrast (standard deviation)
     - Dynamic range (`p95 - p5` intensity spread)
     - Sharpness / blur detection (Laplacian variance)
     - Resolution (`width`, `height`, megapixels)
   - Flags potentially **too dark**, **too bright**, **blurry**, **low-resolution**, and **low-contrast** images using configurable thresholds, with documented heuristic limitations.

5. **Annotation Evaluation (`src/annotation_evaluator.py`)**
   - Compares an independent candidate annotation set against **human-verified ground truth** (explicitly blocking self-comparison).
   - Computes **Intersection over Union (IoU)**, 1-to-1 greedy bounding-box matching, **class-label agreement**, **True Positives (TP)**, **False Positives (FP)**, **False Negatives (FN)**, **Precision**, **Recall**, and **F1 Score** (overall, per-category, and per-image).

6. **Interactive Dashboard & Exports (`app.py`, `src/report_generator.py`)**
   - 7-page Streamlit dashboard: Dataset Overview, Image Gallery, Annotation Workspace, Quality Assurance, Image Quality Analysis, Annotation Evaluation, and Reports & Export.
   - Exports **COCO JSON**, **Annotations CSV**, **Dataset Metadata CSV**, **Annotated Image Previews (ZIP with `LICENSE_AND_ATTRIBUTION.csv`)**, and **QA Reports (Markdown & JSON)**.

---

## Technologies Used

- **Python 3**
- **Streamlit** (Interactive web dashboard & HTML5 canvas component)
- **OpenCV** (`cv2` image quality & Laplacian sharpness analysis)
- **NumPy** & **Pandas** (Numerical metrics & tabular metadata processing)
- **Pillow (PIL)** (Image validation & bounding-box preview rendering)
- **Matplotlib** (Dataset, quality, and QA visualizations)
- **Requests** (Rate-limited API collection)
- **Pytest** (Automated unit & integration tests)

---

## Project Structure

```text
AI-Image-Annotation-QA/
├── app.py                        # 7-page Streamlit dashboard
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
├── README.md                     # Project documentation
├── dataset/
│   ├── images/                   # Category subfolders (Bottle, Cup, Phone, Book, Chair, Bag)
│   ├── annotations/              # Per-image bounding-box JSON files
│   └── metadata.csv              # Provenance, creator, and license metadata
├── src/
│   ├── config.py                 # Shared paths, categories, and filesystem helpers
│   ├── image_collector.py        # Legal dataset collection, license checks & upload
│   ├── annotation_tool.py        # Bounding-box CRUD, persistence & canvas component
│   ├── annotation_validator.py   # 10-point annotation QA validation engine
│   ├── image_quality.py          # OpenCV image quality metrics & flagging
│   ├── annotation_evaluator.py   # IoU matching, precision, recall & agreement
│   └── report_generator.py       # COCO/CSV/preview ZIP & QA report exports
├── examples/                     # Sample evaluation inputs & visual examples
├── reports/                      # Generated QA reports & annotated previews
├── tests/                        # Pytest unit & integration test suite
└── docs/
    └── annotation_guidelines.md  # Consistent labeling & bounding-box guidelines
```

---

## Installation Instructions (Windows / PowerShell)

1. **Clone the repository**
   ```powershell
   git clone <your-repo-url>
   cd "AI Image Annotation and Quality Assurance System"
   ```

2. **Create and activate a Python virtual environment**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **(Optional) Configure API keys in `.env`**
   - **Wikimedia Commons** and **Google Open Images** require **no API key**.
   - For **Pexels**, add `PEXELS_API_KEY=your_key` to `.env`.
   - For **Smithsonian Open Access**, add `SMITHSONIAN_API_KEY=your_data_gov_key` to `.env`.

5. **Launch the Streamlit Dashboard**
   ```powershell
   streamlit run app.py
   ```

---

## How to Collect Images

1. Open **1. Dataset Overview** in the Streamlit dashboard.
2. Under **Collect Legal Images (API)**, choose a source (`Wikimedia Commons`, `Google Open Images`, `Smithsonian Open Access`, or `Pexels`), pick a category (`Bottle`, `Cup`, `Phone`, `Book`, `Chair`, `Bag`, or a custom category), and set the download limit.
3. Or use **Upload Own Photographs** to add your own photos with explicit creator and license metadata.
4. Every saved file is logged in `dataset/metadata.csv` with `filename`, `original_url`, `source_website`, `creator`, `license_name`, `license_url`, `download_date`, `category`, `relative_path`, and `sha256`.

---

## How to Annotate Images

Read [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md) before labeling.

1. Open **3. Annotation Workspace**.
2. Choose an **Active Label** and click-and-drag directly on the image canvas to draw a bounding box.
3. Add multiple boxes per image, edit coordinates/labels, or delete mistakes from the **Bounding Boxes** panel.
4. Click **Save Annotations** to store progress, or **Verify & Save** once reviewed.

---

## How Quality Validation Works

In **4. Quality Assurance**, `src/annotation_validator.py` inspects every file in `dataset/annotations/` and reports:
- **Valid vs. Invalid Annotations** and **Validation Pass Percentage**
- **Error Type Breakdown** across all 10 validation checks
- **Inline Error Inspector** where you can preview the highlighted box and fix labels, coordinates, duplicates, or image dimensions directly

---

## Explanation of IoU, Precision, and Recall

In **6. Annotation Evaluation**, candidate bounding boxes are evaluated against **human-verified ground truth**:

- **Intersection over Union (IoU):** Measures bounding-box overlap between ground truth box $A$ and candidate box $B$:
  $$\text{IoU}(A, B) = \frac{\text{Area}(A \cap B)}{\text{Area}(A \cup B)}$$
- **1-to-1 Matching:** Pairs in the same image are matched greedily in descending IoU order when $\text{IoU} \ge \tau$ (default `0.50`).
- **True Positive (TP):** Matched pair with $\text{IoU} \ge \tau$ and matching class label.
- **False Positive (FP):** Candidate box with $\text{IoU} < \tau$ or wrong class label.
- **False Negative (FN):** Ground-truth box with no matching TP candidate box.
- **Precision & Recall:**
  $$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}$$
- **Class-Label Agreement:** Percentage of geometrically matched boxes ($\text{IoU} \ge \tau$) that share the same category label.

---

## Example Charts & Reports

- **Category Distribution Chart:** [`examples/category_distribution.png`](examples/category_distribution.png)
- **Image Quality Scatter Plot (Brightness vs. Sharpness):** [`examples/image_quality_scatter.png`](examples/image_quality_scatter.png)
- **Generated QA Report (Markdown & JSON):** [`reports/qa_report.md`](reports/qa_report.md) | [`reports/qa_report.json`](reports/qa_report.json)

![Category Distribution](examples/category_distribution.png)
![Image Quality Scatter](examples/image_quality_scatter.png)

---

## Dataset Licensing Information

- This project **does not bundle copyrighted images without permission**.
- All collected images retain their individual source URL, creator name, license name, and license URL in `dataset/metadata.csv`.
- When exporting datasets (`COCO JSON`, `CSV`, or `Annotated Previews ZIP`), attribution and licensing fields are preserved automatically (`LICENSE_AND_ATTRIBUTION.csv`).
- Users are responsible for honoring any attribution requirements (such as `CC BY` / `CC BY-SA`) when redistributing exported datasets.

---

## Running Automated Tests

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

---

## Limitations & Future Improvements

- **Heuristic Image Quality Metrics:** Global Laplacian variance and mean brightness can misflag clean studio product shots (low background texture or white backdrops). Future work: subject-aware foreground masking before blur/brightness scoring.
- **Axis-Aligned Bounding Boxes:** Currently supports 2D `[x1, y1, x2, y2]` detection boxes; future versions can add polygon segmentation masks and YOLO `.txt` export.
- **Multi-Annotator Inter-Rater Agreement:** Add Cohen's Kappa / Fleiss' Kappa across multiple annotator folders.
