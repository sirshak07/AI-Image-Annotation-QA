# Image Annotation Guidelines

Consistent, high-quality bounding-box annotations are essential for training and evaluating reliable computer vision models. Follow these rules when labeling images in the **AI Image Annotation & Quality Assurance System**.

---

## 1. General Bounding-Box Rules

1. **Tight Fit:** Draw the smallest axis-aligned rectangle that completely encloses all visible parts of the object. Leave minimal background margin (ideally 0–3 pixels).
2. **Include All Visible Parts:** If a bottle has a cap or a cup has a handle, include the cap/handle inside the bounding box.
3. **Occluded Objects:**
   - If an object is partially hidden behind another object, enclose only the **visible** extent unless the hidden boundary is unambiguously clear; do not guess wildly into empty space.
   - If an object is more than ~85% occluded and barely recognizable, skip labeling it.
4. **Multiple Objects:** Label **every** clearly visible instance of the target categories in an image, not just one foreground object.
5. **Truncated (Cut-Off) Objects:** If an object extends past the image edge, clamp the bounding box right to the image border (`0` or `width`/`height`). Never draw coordinates outside the image boundaries.
6. **Minimum Size:** Avoid labeling tiny background specks smaller than `10 x 10` pixels (`100 px^2`).
7. **No Duplicate Boxes:** Do not draw two overlapping boxes for the same single object instance.

---

## 2. Category Definitions & Edge Cases

| Category | What to Include | Common Edge Cases / Do Not Confuse With |
| --- | --- | --- |
| **Bottle** | Plastic, glass, or metal bottles (water bottles, wine bottles, soda bottles, jars with narrow necks). Include cap/neck. | Do not label open drinking glasses or mugs as `Bottle`. |
| **Cup** | Mugs, teacups, espresso cups, paper coffee cups, and drinking glasses. Include handles and saucers only if inseparable; prefer boxing just the cup/mug. | Do not include a standalone spoon unless it sits inside the cup silhouette. |
| **Phone** | Smartphones, feature phones, landline handsets/desk phones. | Do not label tablets, laptops, or calculators as `Phone`. |
| **Book** | Hardcover/paperback books, open books, notebooks, and individually distinguishable books on a shelf. | If books are tightly packed in a distant blur where individual spines cannot be separated, avoid labeling a giant unreadable block. |
| **Chair** | Dining chairs, office chairs, armchairs, stools with backs, and folding chairs. Include legs and armrests. | Multi-seat sofas/couches should only be labeled if a new `Sofa` category is added. |
| **Bag** | Backpacks, handbags, tote bags, messenger bags, briefcases, duffle bags, and suitcases. Include straps when compact, or focus on the main body + attached handles. | Plastic grocery wrappers lying flat are usually not `Bag` unless clearly shaped as a carrier bag. |

---

## 3. Adding New Categories

When adding a new category via **Dataset Overview → Manage Categories**:
- Use singular, Title Case names (e.g., `Laptop`, `Lamp`, `Keyboard`).
- Avoid overlapping synonyms with existing classes (e.g., do not add `Mug` if `Cup` already covers mugs unless your project explicitly distinguishes them).

---

## 4. Review & Verification Workflow

1. **Initial Annotation (`annotated`):** Annotator draws boxes for all visible target objects and clicks **Save Annotations**.
2. **Automated QA Check:** Run **Quality Assurance** to verify there are no missing labels, out-of-bounds boxes, negative coordinates, zero-area boxes, tiny boxes, or duplicate boxes.
3. **Human Verification (`verified`):** A reviewer inspects the image and boxes, confirms tight fit and correct labels, and clicks **Verify & Save**. Only `verified` annotations are used as Ground Truth in **Annotation Evaluation**.
