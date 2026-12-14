"""Build every revision table and figure from saved experiment outputs (no hand-entered numbers).

    python make_paper_assets.py

Reads   outputs_r1/  (revision protocol) and outputs/ (original submission, for the reproduction table)
Writes  outputs_r1/paper_assets/figures/*.png   (300 dpi)
        outputs_r1/paper_assets/tables/*.csv
        outputs_r1/paper_assets/Tables_and_Figures_R1.docx
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import pandas as pd
import seaborn as sns
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image

from liver_cancer.enhancement import ENHANCEMENT_METHODS
from liver_cancer.revision import paired_stage_comparison, per_class_intervals, preprocess_image
from liver_cancer.segmentation import SEGMENTATION_METHODS

ROOT = Path(__file__).resolve().parent
R1 = Path(os.environ.get("R1_OUTPUTS", ROOT / "outputs_r1"))
ORIGINAL = ROOT / "outputs"
ASSETS = R1 / "paper_assets"
FIGURES = ASSETS / "figures"
TABLES = ASSETS / "tables"

MODELS = ["resnet18", "densenet121", "efficientnet_b0", "mobilenet_v3_small", "convnext_tiny", "swin_t"]
MODEL_NAMES = {
    "resnet18": "ResNet-18", "densenet121": "DenseNet-121", "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v3_small": "MobileNetV3-Small", "convnext_tiny": "ConvNeXt-Tiny", "swin_t": "Swin-T",
}
STAGES = ["A0_baseline", "A1_enhancement", "A2_enhancement_segmentation", "A3_full_framework"]
METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro_ovr"]
METRIC_NAMES = {"accuracy": "Accuracy", "precision_macro": "Macro precision", "recall_macro": "Macro recall",
                "f1_macro": "Macro F1", "auc_macro_ovr": "Macro AUC"}
PROTOCOL_NAMES = {"grouped": "duplicate-free grouped split", "image_level": "image-level split"}
METHOD_NAMES = {
    "original": "Original", "clahe": "CLAHE", "histogram_equalization": "Histogram equalization", "gamma": "Gamma correction",
    "unsharp_mask": "Unsharp masking", "neutrosophic": "Neutrosophic", "otsu": "Otsu", "adaptive_threshold": "Adaptive threshold",
    "kmeans": "K-means", "gaussian_mixture": "Gaussian mixture", "fuzzy_cmeans": "Fuzzy C-means", "watershed": "Watershed",
    "none": "None (standardized)", "pca": "PCA", "anova": "ANOVA F", "mutual_information": "Mutual information",
    "l1_logistic": "L1 logistic", "extra_trees": "Extra Trees", "none (unscaled, original submission)": "None, unscaled",
}
PALETTE = ["#2F5D8A", "#4F9A94", "#E0A030", "#B5543C", "#7A5C99", "#6B8E23"]
SCORE_FLOOR = 0.90   # common lower y-limit of the result figures, so that they can be compared directly
PRINT_WIDTH = 6.5    # inches: every figure is printed at this width in the manuscript
MIN_PRINT_PT = 8.0   # smallest font size at print size
CLASS_ABBR = {"Angiosarcoma": "AS", "Cholangiocarcinoma": "CC", "Healthy": "Healthy", "Hemangioma": "HEM",
              "Hepatocellular_Carcinoma": "HCC"}

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 100, "savefig.dpi": 300,
                     "font.family": ["Arial", "DejaVu Sans"]})

CONTROL_FACTS: dict[str, float] = {}                         # measured in figure_controls, quoted in Table 15
TABLE_LIST: list[tuple[str, str, pd.DataFrame, str]] = []   # (id, caption, frame, note)
FIGURE_LIST: list[tuple[str, str, Path]] = []                # (id, caption, path)


def cls(name: str) -> str:
    return name.replace("_", " ")


def short_cls(name: str) -> str:
    return {"Hepatocellular_Carcinoma": "HCC", "Cholangiocarcinoma": "Cholangio.", "Angiosarcoma": "Angiosarc."}.get(name, name)


def method(name: str) -> str:
    return METHOD_NAMES.get(name, name)


def add_table(table_id: str, caption: str, frame: pd.DataFrame, note: str = "") -> None:
    frame.to_csv(TABLES / f"{table_id}.csv", index=False, encoding="utf-8-sig")
    TABLE_LIST.append((table_id, caption, frame, note))


def _enlarge_text(figure: plt.Figure) -> None:
    """Enlarge any text that would print below MIN_PRINT_PT when the figure is printed PRINT_WIDTH inches wide."""
    from matplotlib.text import Text

    smallest = MIN_PRINT_PT * figure.get_figwidth() / PRINT_WIDTH
    changed = False
    for text in figure.findobj(Text):
        if text.get_text().strip() and text.get_fontsize() < smallest:
            text.set_fontsize(smallest)
            changed = True
    if changed and figure.get_layout_engine() is None and getattr(figure, "_relayout", True):
        try:
            figure.tight_layout()
        except Exception:  # layouts with manually placed axes keep their positions
            pass


def add_figure(figure_id: str, caption: str, figure: plt.Figure) -> None:
    _enlarge_text(figure)
    path = FIGURES / f"{figure_id}.png"
    figure.savefig(path, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(figure)
    FIGURE_LIST.append((figure_id, caption, path))


# --------------------------------------------------------------------------- loading
def load_runs() -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in R1.glob("*/*/seed*/*/run.json")]
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame, protocol: str, stage: str) -> pd.DataFrame:
    part = runs[(runs.protocol == protocol) & (runs.stage == stage)]
    if part.empty:
        return pd.DataFrame()
    rows = []
    for model in [m for m in MODELS if m in set(part.model)]:
        sub = part[part.model == model]
        row = {"Model": MODEL_NAMES[model], "Seeds": len(sub)}
        for metric in METRICS:
            mean, sd = sub[metric].mean(), sub[metric].std(ddof=1) if len(sub) > 1 else float("nan")
            row[METRIC_NAMES[metric]] = f"{mean:.3f}" + (f" ± {sd:.3f}" if len(sub) > 1 else "")
        first = sub.sort_values("seed").iloc[0]
        row[f"Macro F1 95% CI (seed {int(first.seed)})"] = f"{first.f1_macro_ci_low:.3f}–{first.f1_macro_ci_high:.3f}"
        row["_f1"] = sub["f1_macro"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def selection(protocol: str) -> dict:
    path = R1 / protocol / "selection.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def stage_label(stage: str, sel: dict) -> str:
    return {
        "A0_baseline": "A0 Baseline (original images)",
        "A1_enhancement": f"A1 + Enhancement ({method(sel.get('enhancement', '?'))})",
        "A2_enhancement_segmentation": f"A2 + Foreground mask ({method(sel.get('segmentation', '?'))})",
        "A3_full_framework": f"A3 + Feature optimization ({method(sel.get('feature_optimization', '?'))}) = full framework",
    }[stage]


# --------------------------------------------------------------------------- figures: data
def figure_workflow(sel: dict) -> None:
    width, height = PRINT_WIDTH, 3.35
    figure = plt.figure(figsize=(width, height))
    figure._relayout = False
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")

    def box(x, y, w, h, text, color):
        axis.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#22313F", linewidth=0.9, zorder=2))
        axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, linespacing=1.15, zorder=3)

    def arrow(x1, y1, x2, y2):
        axis.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "-|>", "color": "#22313F", "lw": 1.0,
                                                                   "shrinkA": 0, "shrinkB": 0})

    def row(xs_widths, y, h, texts, color, gap):
        x, placed = 0.02, []
        for w, text in zip(xs_widths, texts):
            box(x, y, w, h, text, color)
            placed.append((x, w))
            x += w + gap
        for (x1, w1), (x2, _) in zip(placed, placed[1:]):
            arrow(x1 + w1, y + h / 2, x2, y + h / 2)
        return placed

    label = {"fontsize": 8.5, "fontweight": "bold", "va": "bottom"}
    axis.text(0.02, 3.12, "(a) Data audit and leakage-controlled split", **label)
    row([1.22, 1.22, 1.5, 1.92], 2.33, 0.72,
        ["11,991 JPEG files\n5 class folders", "Exact-copy\nremoval\n(SHA-256)",
         "Near-duplicate\nfamilies (flip-\ninvariant\ncorrelation)",
         "Stratified grouped split\n(families never cross\npartitions): train /\nvalidation / test"], "#E8EEF4", 0.19)
    axis.text(0.02, 2.0, "(b) Classification pipeline (green: highest-ranked of six methods, chosen on validation data)", **label)
    pipeline = row([1.04, 1.04, 1.42, 1.18, 1.06], 0.04, 0.66,
                   ["Enhancement", "Foreground\nmask", "Pretrained backbone,\n4-stage pooling\n+ concatenation",
                    "Feature\noptimization", "Head and\nclass\nprobabilities"], "#FFF4E0", 0.155)
    benchmarks = ((0, "Enhancement\nbenchmark", sel.get("enhancement")), (1, "Foreground\nbenchmark", sel.get("segmentation")),
                  (3, "Feature-selection\nbenchmark", sel.get("feature_optimization")))
    for index, title, choice in benchmarks:
        x, w = pipeline[index]
        name = method(choice or "—").replace("Mutual information", "Mutual\ninformation")
        box(x, 1.08, w, 0.76, f"{title}\n→ {name}", "#EAF4EA")
        arrow(x + w / 2, 1.08, x + w / 2, 0.7)
    add_figure("Fig01_workflow", "Workflow of the revised study. (a) Duplicate audit and leakage-controlled split. "
               "(b) Classification pipeline applied to images resized to 224 × 224 pixels; each green box is a benchmark of six "
               "alternatives run on validation images only, and its rank-1 method is used in the pipeline. Configurations A0–A3 "
               "switch these stages on cumulatively.", figure)


def figure_and_table_dataset(audit: pd.DataFrame, by_class: pd.DataFrame, summary: dict, splits: dict[str, pd.DataFrame]) -> None:
    classes = [c for c in by_class["class"] if c != "Total"]
    figure, axis = plt.subplots(figsize=(6.5, 3.0))
    x = np.arange(len(classes))
    files = by_class.set_index("class").loc[classes, "files"]
    unique = by_class.set_index("class").loc[classes, "unique_images"]
    b1 = axis.bar(x - 0.2, files, 0.4, label="Files in folder", color="#9DB4CC")
    b2 = axis.bar(x + 0.2, unique, 0.4, label="Unique images (exact copies removed)", color="#2F5D8A")
    axis.bar_label(b1, fontsize=8, padding=2)
    axis.bar_label(b2, fontsize=8, padding=2)
    axis.set_xticks(x, [cls(c).replace(" Carcinoma", "\nCarcinoma") for c in classes])
    axis.set_ylabel("Images")
    axis.set_ylim(0, files.max() * 1.12)
    axis.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axis.spines[["top", "right"]].set_visible(False)
    add_figure("Fig02_class_distribution", f"Class distribution before and after removal of byte-identical copies "
               f"({summary['files']:,} files; {summary['unique_images']:,} unique images).", figure)

    rows = []
    for c in classes:
        row = {"Class": cls(c), "Files": int(files[c]), "Unique images": int(unique[c])}
        row["Near-duplicate families"] = int(by_class.set_index("class").loc[c, "near_duplicate_families"])
        for name, frame in splits.items():
            counts = frame[frame.label == c].split.value_counts()
            tag = "Image-level" if name == "image_level" else "Grouped"
            for s in ("train", "validation", "test"):
                row[f"{tag} {s}"] = int(counts.get(s, 0))
        rows.append(row)
    table = pd.DataFrame(rows)
    total = {"Class": "Total", **{k: int(table[k].sum()) for k in table.columns if k != "Class"}}
    total["Near-duplicate families"] = int(summary["near_duplicate_families"])
    table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    add_table("Table03_dataset_and_splits", "Dataset composition and the two evaluation splits. The image-level split is the "
              "stratified 70/15/15 split of the original submission (reproduced exactly); the grouped split removes byte-identical "
              "copies and keeps every near-duplicate family in a single partition.", table,
              "Families: connected components of flip-invariant thumbnail correlation > "
              f"{summary['family_threshold']}; family totals do not sum over classes because {summary['mixed_label_families']} "
              "families contain images from more than one class.")


def copies_text(copies: dict) -> str:
    """{'4': 2908, '8': 43} -> '2,908 images ×4, 43 images ×8'."""
    items = sorted(((int(k), int(v)) for k, v in copies.items()), key=lambda kv: -kv[1])
    return ", ".join(f"{count:,} image{'s' if count != 1 else ''} ×{copies_n}" for copies_n, count in items)


def table_dataset_card(audit: pd.DataFrame, by_class: pd.DataFrame, summary: dict) -> None:
    import yaml

    card = yaml.safe_load((ROOT / "configs" / "revision.yaml").read_text(encoding="utf-8"))["dataset_card"]
    observed = by_class.set_index("class")
    rows = [
        {"Property": "Source", "Dataset page (uploader)": f"{card['title']}, {card['uploader']}, {card['url']}, version {card['version']}",
         "This study's audit": "Downloaded copy audited file by file"},
        {"Property": "License", "Dataset page (uploader)": card["licence"], "This study's audit": "—"},
        {"Property": "Origin, patients, labeling", "Dataset page (uploader)": card["stated_source"], "This study's audit": "Not recoverable from the files"},
        {"Property": "Modality", "Dataset page (uploader)": card["stated_modality"],
         "This study's audit": "Not verifiable from the JPEG files (no acquisition metadata)"},
        {"Property": "Total images", "Dataset page (uploader)": f"{card['stated_total']:,} (class counts listed sum to {sum(card['stated_class_counts'].values()):,})",
         "This study's audit": f"{summary['files']:,} files; {summary['unique_images']:,} distinct images"},
    ]
    for c, n in card["stated_class_counts"].items():
        rows.append({"Property": f"  {cls(c)}", "Dataset page (uploader)": f"{n:,}",
                     "This study's audit": f"{int(observed.loc[c, 'files']):,} files; {int(observed.loc[c, 'unique_images']):,} distinct"})
    representatives = audit[audit.is_representative]
    family_size = representatives.groupby("family").size()
    multi_family = int(family_size[family_size > 1].sum())
    rows.append({"Property": "Augmentation / duplication", "Dataset page (uploader)": card["stated_augmentation"],
                 "This study's audit": f"Byte-identical copies per distinct image: {copies_text(summary['copies_per_unique_image'])} "
                                       "(the class folders largely repeat the same image set); "
                                       f"{multi_family:,} distinct images are near-identical to, or flipped/rotated versions of, other images; "
                                       f"{summary['mixed_label_families']} near-duplicate families span more than one class"})
    add_table("Table01_dataset_card_vs_audit", f"Dataset description published by the uploader (accessed {card['accessed']}) "
              "compared with the audit performed in this study.", pd.DataFrame(rows))


def table_duplicates(by_class: pd.DataFrame, summary: dict, leakage: dict) -> None:
    table = by_class.rename(columns={
        "class": "Class", "files": "Files", "unique_images": "Unique images", "exact_copies_removed": "Byte-identical copies",
        "near_duplicate_families": "Near-duplicate families", "unique_images_in_mixed_label_families": "Images in mixed-label families"})
    table["Class"] = table["Class"].map(cls)
    add_table("Table04_duplicate_audit", "Duplicate audit of the image folders.", table,
              f"Stored copies per unique image: {copies_text(summary['copies_per_unique_image'])}. Byte-identical copies across classes: "
              f"{summary['exact_duplicates_across_classes']}. Mixed-label families: {summary['mixed_label_families']}. A mixed-label "
              "family is counted once in every class it contains, so per-class family counts sum to more than the total.")
    rows = []
    for name, rep in leakage.items():
        rows.append({"Split": PROTOCOL_NAMES[name].capitalize(), "Test images": rep["test_images"],
                     "Test images with a byte-identical copy in training": f"{rep['test_with_exact_copy_in_train']:.1%}",
                     "Test images with a near-duplicate family member in training": f"{rep['test_with_family_member_in_train']:.1%}",
                     "Validation images with a byte-identical copy in training": f"{rep['validation_with_exact_copy_in_train']:.1%}"})
    add_table("Table05_leakage", "Train–test overlap under the two splits.", pd.DataFrame(rows))


def figure_duplicates(audit: pd.DataFrame) -> None:
    from liver_cancer.revision import flip_invariant_similarity

    sizes = audit.groupby("sha256").size()
    copies = audit[audit.sha256 == sizes[sizes == 4].index[0]].sort_values("name")
    reps = audit[audit.is_representative]
    family_sizes = reps.groupby("family").size()
    family_labels = reps.groupby("family").label.nunique()
    members = reps[reps.family == family_sizes[(family_sizes >= 4) & (family_labels == 1)].index[0]].sort_values("name").head(4)
    pairs = []
    for family in family_labels[family_labels > 1].index:
        group = reps[reps.family == family].reset_index(drop=True)
        similarity = flip_invariant_similarity(group.path.tolist())
        different = group.label.to_numpy()[:, None] != group.label.to_numpy()[None, :]
        i, j = np.unravel_index(np.where(different, similarity, -1).argmax(), similarity.shape)
        pairs.append((similarity[i, j], group.iloc[i], group.iloc[j]))
    pairs.sort(key=lambda t: -t[0])
    cross = pd.DataFrame([item for _, a, b in pairs[:2] for item in (a, b)])
    assert copies.label.nunique() == 1 and members.label.nunique() == 1
    rows = ((copies, f"Byte-identical copies: four files in the {cls(copies.label.iloc[0])} folder, one image"),
            (members, f"One near-duplicate family in the {cls(members.label.iloc[0])} folder (flipped / rotated versions)"),
            (cross, "Near-duplicate pairs filed under different classes"))
    def aligned(reference: str, path: str) -> tuple[np.ndarray, str]:
        """Image at `path`, flipped (if needed) to the orientation that best matches `reference`."""
        image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        thumb = lambda p: cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        ref = thumb(reference)
        own = thumb(path).reshape(32, 32)
        options = {"": (own, image), "flipped left–right": (own[:, ::-1], image[:, ::-1]),
                   "flipped up–down": (own[::-1, :], image[::-1, :]), "rotated 180°": (own[::-1, ::-1], image[::-1, ::-1])}
        name = max(options, key=lambda k: np.corrcoef(ref, options[k][0].ravel())[0, 1])
        return options[name][1], name

    # Fixed layout in inches: a bold heading above each row; only the bottom row has image titles (class and display
    # orientation), because its images come from different class folders. File names are not shown.
    width, left, right, wspace = 6.5, 0.01, 0.99, 0.06
    cell = width * (right - left) / (4 + 3 * wspace)
    heading, gap, titles, bottom = 0.24, 0.16, (2 * 8 * 1.25 + 6) / 72, 0.24
    ratios = [heading, cell, gap + heading, cell, gap + heading + titles, cell, bottom]
    height = sum(ratios)
    figure = plt.figure(figsize=(width, height))
    grid = figure.add_gridspec(7, 4, height_ratios=ratios, hspace=0, wspace=wspace, left=left, right=right, top=1, bottom=0)
    figure._relayout = False
    for row, (frame, text) in enumerate(rows):
        axes = [figure.add_subplot(grid[2 * row + 1, col]) for col in range(4)]
        top = axes[0].get_position().y1 + ((titles if row == 2 else 0) + 0.05) / height
        figure.text(left, top, text, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
        for col, axis in enumerate(axes):
            axis.axis("off")
            if col >= len(frame):
                continue
            item = frame.iloc[col]
            if row == 2:
                flip = ""
                if col % 2 == 1:
                    image, flip = aligned(frame.iloc[col - 1].path, item.path)
                else:
                    image = cv2.cvtColor(cv2.imread(item.path), cv2.COLOR_BGR2RGB)
                axis.set_title(cls(item.label) + "\n" + (f"[displayed {flip}]" if flip else " "), fontsize=8)
            else:
                image = cv2.cvtColor(cv2.imread(item.path), cv2.COLOR_BGR2RGB)
            axis.imshow(image)
        if row == 2:
            for k, (score, a, b) in enumerate(pairs[:2]):
                axes[2 * k].annotate(f"r = {score:.3f}", xy=(1.03, -0.12), xycoords="axes fraction", ha="center",
                                     fontsize=8)
    add_figure("Fig03_duplicate_examples", "Examples from the duplicate audit. Top: four byte-identical files. Middle: distinct files "
               "of one near-duplicate family. Bottom: the two most similar cross-class pairs (flip-invariant thumbnail correlation r), "
               "i.e. the same slice stored under two diagnoses; the second image of each pair is displayed in the orientation that "
               "matches the first.", figure)


def figure_controls(manifest: pd.DataFrame) -> None:
    from liver_cancer.revision import preprocess_image

    from matplotlib.patches import Rectangle

    from liver_cancer.revision import body_mask

    test = manifest[manifest.split == "test"].sort_values("path")
    classes = sorted(test.label.unique())
    gain = 4
    figure, axes = plt.subplots(3, 5, figsize=(6.5, 4.5))
    for col, c in enumerate(classes):
        path = test[test.label == c].path.iloc[0]
        for row, (variant, title) in enumerate((("none", "Full image"), ("control-body_only", "Body only"),
                                                ("control-corners_only", f"Corner patches only\n(display gain ×{gain})"))):
            image = preprocess_image(path, "original", variant, 224)
            if variant == "control-corners_only":
                image = np.clip(image.astype(np.int32) * gain, 0, 255).astype(np.uint8)
            axes[row, col].imshow(image)
            if variant == "control-corners_only":
                for x0 in (0, 224 - 32):
                    for y0 in (0, 224 - 32):
                        axes[row, col].add_patch(Rectangle((x0 - 0.5, y0 - 0.5), 32, 32, fill=False, edgecolor="#E0A030",
                                                           linestyle="--", linewidth=0.9))
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(cls(c).replace("Hepatocellular ", "Hepatocellular\n"), fontsize=8.5)
            if col == 0:
                axes[row, col].set_ylabel(title, fontsize=8.5)
    figure.tight_layout()

    # How often does the body reach into the corner patches? (measured on the test partition, reported in the caption)
    touched = []
    for path in test.path:
        mask = body_mask(preprocess_image(path, "original", "none", 224)) > 0
        corners = np.concatenate([mask[:32, :32].ravel(), mask[:32, -32:].ravel(), mask[-32:, :32].ravel(), mask[-32:, -32:].ravel()])
        touched.append(corners.mean() > 0.01)
    CONTROL_FACTS["corners_with_body"] = float(np.mean(touched))
    add_figure("Fig15_control_inputs", "Inputs used in the shortcut controls (one test image per class): full image; body only "
               "(everything outside the body mask set to zero); and the four 32×32 corner patches only (dashed boxes, 8% of the "
               f"image; intensities multiplied by {gain} for display only). The patches exclude the center of the slice, but in "
               f"{CONTROL_FACTS['corners_with_body']:.0%} of test images they include part of the body (pixels inside the body "
               "mask, typically the body wall).", figure)


def figure_class_samples(audit: pd.DataFrame) -> None:
    reps = audit[audit.is_representative].sort_values("name")
    classes = sorted(reps.label.unique())
    figure, axes = plt.subplots(1, 5, figsize=(6.5, 2.0))
    for axis, c in zip(axes, classes):
        item = reps[reps.label == c].iloc[0]
        axis.imshow(cv2.cvtColor(cv2.imread(item.path), cv2.COLOR_BGR2RGB))
        axis.set_title(cls(c).replace("Hepatocellular ", "Hepatocellular\n"), fontsize=8.5)
        axis.axis("off")
    figure.tight_layout()
    add_figure("Fig04_class_samples", "Representative image from each class folder (first unique file in alphabetical order).", figure)


# --------------------------------------------------------------------------- benchmarks
def benchmarks(protocol: str, sel: dict, manifest: pd.DataFrame, primary: bool) -> None:
    base = R1 / protocol / "benchmarks"
    tag = "" if primary else "_image_level"
    suffix = "" if primary else " (image-level split; supplementary)"
    if not (base / "enhancement" / "enhancement_comparison.csv").exists():
        return
    enh = pd.read_csv(base / "enhancement" / "enhancement_comparison.csv")
    validation = manifest[manifest.split == "validation"]
    table = pd.DataFrame({"Rank": enh["rank"], "Method": enh.method.map(method), "Entropy": enh.entropy.round(3),
                          "Contrast (SD)": enh.contrast.round(2), "Laplacian sharpness": enh.sharpness.round(1),
                          "Composite score": enh.quality_proxy.round(3)})
    add_table(f"Table06_enhancement{tag}", f"Enhancement benchmark on validation images{suffix}. The composite score is the mean "
              "of the three metrics after z-standardization across the six methods (population SD); higher is better.", table,
              f"Balanced sample of {len(pd.read_csv(base / 'enhancement' / 'enhancement_detailed.csv')) // 6} validation images "
              f"(of {len(validation)}). Selected: {method(sel['enhancement'])}.")
    if primary:
        detailed = enh.set_index("method")[["entropy", "contrast", "sharpness", "quality_proxy"]]
        normalized = (detailed - detailed.min()) / (detailed.max() - detailed.min())
        figure, axis = plt.subplots(figsize=(6.5, 3.0))
        normalized.loc[enh.method].rename(index=method).rename(columns={"entropy": "Entropy", "contrast": "Contrast",
            "sharpness": "Sharpness", "quality_proxy": "Composite"}).plot.bar(ax=axis, color=PALETTE[:4], width=0.8)
        axis.set_ylabel("Min–max normalized value")
        axis.set_xlabel("")
        axis.set_ylim(0, 1.02)
        axis.set_xticklabels(axis.get_xticklabels(), rotation=20, ha="right")
        axis.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        axis.spines[["top", "right"]].set_visible(False)
        add_figure("Fig06_enhancement_benchmark", "Enhancement benchmark on validation images. For display, each metric and "
                   "the composite score are rescaled to 0–1 across the six methods; the composite score itself is the mean of "
                   "the z-standardized metrics.", figure)

    seg = pd.read_csv(base / "segmentation" / "segmentation_comparison.csv")
    table = pd.DataFrame({"Rank": seg["rank"], "Method": seg.method.map(method), "Contrast": seg.contrast.round(3),
                          "Compactness": seg.compactness.round(3), "Area plausibility": seg.area_plausibility.round(3),
                          "Proxy score": seg.proxy_score.round(3)})
    add_table(f"Table07_segmentation{tag}", f"Unsupervised foreground-extraction benchmark on validation tumor-class images after "
              f"{method(sel['enhancement'])} enhancement{suffix}. Proxy = 0.50·contrast + 0.25·compactness + 0.25·area plausibility; "
              "it is not a measure of tumor-segmentation accuracy (no expert masks exist).", table,
              f"Selected: {method(sel['segmentation'])}.")
    if primary:
        figure, axis = plt.subplots(figsize=(6.5, 2.9))
        axis.bar(seg.method.map(method), seg.proxy_score, color="#4F9A94")
        axis.bar_label(axis.containers[0], fmt="%.3f", fontsize=8)
        axis.set_ylabel("Proxy score")
        plt.setp(axis.get_xticklabels(), rotation=20, ha="right")
        axis.spines[["top", "right"]].set_visible(False)
        add_figure("Fig08_segmentation_benchmark", "Unsupervised foreground-extraction benchmark (proxy score; no expert masks).", figure)

    feat = pd.read_csv(base / "features" / "feature_optimization_comparison.csv")
    table = pd.DataFrame({"Rank": feat["rank"].map(lambda r: "" if pd.isna(r) else int(r)), "Method": feat.method.map(method),
                          "Features kept": feat.selected_features, "Validation accuracy": feat.accuracy.round(3),
                          "Validation macro F1": feat.macro_f1.round(3)})
    add_table(f"Table08_feature_optimization{tag}", "Feature-optimization benchmark on frozen ImageNet ResNet-18 multi-scale "
              f"embeddings (960-D) of the enhanced and masked validation images{suffix}. All methods receive standardized features "
              "and the same logistic-regression classifier; the last row reproduces the unscaled 'no reduction' setting of the "
              "original submission.", table, f"Selected: {method(sel['feature_optimization'])}.")
    if primary:
        figure, axis = plt.subplots(figsize=(6.5, 2.9))
        colors = ["#2F5D8A"] * (len(feat) - 1) + ["#B0B0B0"]
        axis.bar(feat.method.map(method), feat.macro_f1, color=colors)
        axis.bar_label(axis.containers[0], fmt="%.3f", fontsize=8)
        axis.set_ylabel("Validation macro F1")
        axis.set_ylim(0, 1.05)
        plt.setp(axis.get_xticklabels(), rotation=25, ha="right")
        axis.spines[["top", "right"]].set_visible(False)
        add_figure("Fig09_feature_benchmark", "Feature-optimization benchmark (validation macro F1). Grey: unscaled features as in "
                   "the original submission, showing that the earlier PCA advantage came largely from standardization.", figure)


def figure_examples(sel: dict, manifest: pd.DataFrame) -> None:
    tumour = manifest[(manifest.split == "validation") & (manifest.label == "Hepatocellular_Carcinoma")].sort_values("path").iloc[0]
    image = cv2.resize(cv2.cvtColor(cv2.imread(tumour.path), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
    figure, axes = plt.subplots(2, 3, figsize=(6.5, 4.7))
    for axis, (name, fn) in zip(axes.flat, ENHANCEMENT_METHODS.items()):
        axis.imshow(fn(image))
        axis.set_title(method(name) + (" (selected)" if name == sel["enhancement"] else ""), fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    add_figure("Fig05_enhancement_examples", f"The six enhancement alternatives applied to one validation image ({Path(tumour.path).name}).", figure)

    enhanced = preprocess_image(tumour.path, sel["enhancement"], "none", 224)
    figure, axes = plt.subplots(2, 3, figsize=(6.5, 4.7))
    for axis, (name, fn) in zip(axes.flat, SEGMENTATION_METHODS.items()):
        mask = fn(enhanced) > 0
        overlay = enhanced.copy()
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([230, 40, 40])).astype(np.uint8)
        axis.imshow(overlay)
        axis.set_title(f"{method(name)} ({mask.mean():.0%} kept)" + (", selected" if name == sel["segmentation"] else ""), fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    add_figure("Fig07_segmentation_examples", f"Foreground masks (red) of the six unsupervised methods on the same image after "
               f"{method(sel['enhancement'])} enhancement. Masks select the largest bright component and need not correspond to the lesion.", figure)


# --------------------------------------------------------------------------- results
def results(runs: pd.DataFrame, sel_main: dict) -> None:
    global SCORE_FLOOR
    protocol = "grouped"
    lowest = runs[(runs.protocol == protocol) & runs.stage.isin(STAGES)][["accuracy", "f1_macro"]].min().min()
    SCORE_FLOOR = min(SCORE_FLOOR, np.floor((lowest - 0.005) * 50) / 50)   # never clip a measured value
    for stage, table_id, fig_id, title in (("A0_baseline", "Table09_baseline", "Fig10_baseline", "baseline (A0, original images)"),
                                           ("A3_full_framework", "Table10_full_framework", "Fig12_full_framework", "full framework (A3)")):
        summary = summarise(runs, protocol, stage)
        if summary.empty:
            continue
        add_table(table_id, f"Test performance of the six classifiers, {title}, on the duplicate-free grouped split. Values are "
                  "mean ± SD over seeds; the CI column is the 95% cluster-bootstrap interval (resampling near-duplicate families) "
                  "of one seed.", summary.drop(columns="_f1"),
                  "AUC is computed from softmax probabilities (one-vs-rest, macro average).")
        part = runs[(runs.protocol == protocol) & (runs.stage == stage)]
        shown = ["accuracy", "f1_macro", "auc_macro_ovr"]
        figure, axis = plt.subplots(figsize=(6.5, 2.9))
        models = [m for m in MODELS if m in set(part.model)]
        x = np.arange(len(models))
        for i, metric in enumerate(shown):
            offset = (i - 1) * 0.22
            for k, model in enumerate(models):
                values = part[part.model == model][metric].to_numpy()
                axis.scatter(np.full(len(values), x[k] + offset), values, s=14, color=PALETTE[i], alpha=0.45, linewidths=0, zorder=2)
                axis.errorbar(x[k] + offset, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else 0, fmt="o",
                              color=PALETTE[i], markersize=6, capsize=3, zorder=3, label=METRIC_NAMES[metric] if k == 0 else None)
        axis.set_xticks(x, [MODEL_NAMES[m].replace("-", "-\n", 1) if len(MODEL_NAMES[m]) > 12 else MODEL_NAMES[m]
                            for m in models])
        axis.set_ylim(SCORE_FLOOR, 1.005)
        axis.axhline(1.0, color="#999999", linewidth=0.6, linestyle=":", zorder=1)
        axis.set_ylabel("Test score")
        axis.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        axis.spines[["top", "right"]].set_visible(False)
        n_seeds = part.groupby("model").size().max()
        add_figure(fig_id, f"Test accuracy, macro F1 and macro AUC for the {title} on the grouped split: large markers show the "
                   f"mean ± SD over {n_seeds} seeds, small markers the individual seeds. The y-axis starts at {SCORE_FLOOR:.2f}; "
                   "precision and recall are given in the corresponding table.", figure)
        confusion_grid(runs, protocol, stage, fig_id.replace("Fig10", "Fig11").replace("Fig12", "Fig13") + "_confusion",
                       f"Test confusion matrices, {title}, grouped split, seed 42.")

    ablation = []
    for model in MODELS:
        row = {"Model": MODEL_NAMES[model]}
        base = None
        for stage in STAGES:
            part = runs[(runs.protocol == protocol) & (runs.stage == stage) & (runs.model == model)]
            if part.empty:
                continue
            mean, sd = part.f1_macro.mean(), part.f1_macro.std(ddof=1)
            base = mean if stage == "A0_baseline" else base
            delta = "" if stage == "A0_baseline" or base is None else f" ({mean - base:+.3f})"
            row[stage_label(stage, sel_main)] = f"{mean:.3f}" + (f" ± {sd:.3f}" if len(part) > 1 else "") + delta
        if len(row) > 1:
            ablation.append(row)
    if ablation:
        add_table("Table11_ablation", "Grouped split: test macro F1 (mean ± SD over seeds) as each framework stage is added; "
                  "brackets give the change relative to the baseline.", pd.DataFrame(ablation))
        paired_table(runs, protocol)
        figure, axis = plt.subplots(figsize=(5.8, 3.2))
        part = runs[(runs.protocol == protocol) & runs.stage.isin(STAGES)]
        stages = [s for s in STAGES if s in set(part.stage)]
        x = np.arange(len(stages))
        for k, model in enumerate([m for m in MODELS if m in set(part.model)]):
            sub = part[part.model == model].groupby("stage").f1_macro
            means, sds = sub.mean().reindex(stages), sub.std(ddof=1).reindex(stages).fillna(0)
            shift = (k - 2.5) * 0.04
            axis.errorbar(x + shift, means, yerr=sds, marker="o", markersize=5, capsize=3, linewidth=1.4,
                          color=PALETTE[k], label=MODEL_NAMES[model])
        short = {"A0_baseline": "A0\nbaseline", "A1_enhancement": f"A1\n+ {method(sel_main.get('enhancement', '?'))}",
                 "A2_enhancement_segmentation": f"A2\n+ {method(sel_main.get('segmentation', '?'))} mask",
                 "A3_full_framework": f"A3\n+ {method(sel_main.get('feature_optimization', '?'))}\n(full framework)"}
        axis.set_xticks(x, [short[s] for s in stages])
        axis.set_ylim(SCORE_FLOOR, 1.005)
        axis.axhline(1.0, color="#999999", linewidth=0.6, linestyle=":", zorder=1)
        axis.set_ylabel("Test macro F1")
        axis.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
        axis.spines[["top", "right"]].set_visible(False)
        add_figure("Fig14_ablation", "Grouped split: test macro F1 (mean ± SD over seeds) as each "
                   f"framework stage is added cumulatively. The y-axis starts at {SCORE_FLOOR:.2f}.", figure)

    rows = []
    for model in MODELS:
        for stage in ("A0_baseline", "A3_full_framework"):
            row = {"Model": MODEL_NAMES[model], "Configuration": stage_label(stage, sel_main).split(" (")[0].replace(" + Feature optimization", " Full framework")}
            for proto in ("image_level", "grouped"):
                part = runs[(runs.protocol == proto) & (runs.stage == stage) & (runs.model == model) & (runs.seed == 42)]
                for metric in ("accuracy", "f1_macro"):
                    row[f"{PROTOCOL_NAMES[proto].split(' split')[0].capitalize()} — {METRIC_NAMES[metric]}"] = (
                        f"{part[metric].iloc[0]:.3f}" if not part.empty else "pending")
            rows.append(row)
    add_table("Table12_split_comparison", "Effect of train–test duplication: the same models and settings evaluated on the original "
              "image-level split and on the duplicate-free grouped split (seed 42).", pd.DataFrame(rows))

    best = runs[(runs.protocol == protocol) & (runs.stage == "A3_full_framework") & (runs.seed == 42)]
    if not best.empty:
        top = best.sort_values("f1_macro", ascending=False).iloc[0]
        predictions = pd.read_csv(R1 / protocol / "A3_full_framework" / "seed42" / top.model / "test_predictions.csv")
        per_class = per_class_intervals(predictions.label.to_numpy(), predictions.predicted.to_numpy(),
                                        predictions.family.to_numpy())
        fmt = lambda r, m: f"{r[m]:.3f} [{r[m + '_ci_low']:.3f}, {r[m + '_ci_high']:.3f}]"  # noqa: E731
        rows = [{"Class": cls(r["class"]), "Precision [95% CI]": fmt(r, "precision"),
                 "Recall (sensitivity) [95% CI]": fmt(r, "recall"), "F1 [95% CI]": fmt(r, "f1"),
                 "Test images": int(r.support)} for _, r in per_class.iterrows()]
        add_table("Table13_per_class", f"Per-class test results of the best full-framework model on the grouped split "
                  f"({MODEL_NAMES[top.model]}, seed 42), with 95% cluster-bootstrap intervals (2,000 resamples of "
                  "near-duplicate families).", pd.DataFrame(rows))

    control_rows = []
    for model in MODELS:
        row = {"Model": MODEL_NAMES[model]}
        for stage, label in (("A0_baseline", "Full image (A0)"), ("C1_body_only", "Body only (background zeroed)"),
                             ("C2_corners_only", "Corner patches only (center removed)")):
            part = runs[(runs.protocol == protocol) & (runs.stage == stage) & (runs.model == model)]
            for metric in ("accuracy", "f1_macro"):
                row[f"{label} — {METRIC_NAMES[metric]}"] = (f"{part[metric].mean():.3f}" + (f" ± {part[metric].std(ddof=1):.3f}" if len(part) > 1 else "")) if not part.empty else ""
        if any(runs[(runs.protocol == protocol) & (runs.model == model)].stage.str.startswith("C")):
            control_rows.append(row)
    if control_rows:
        corner_note = (f" In {CONTROL_FACTS['corners_with_body']:.0%} of test images the corner patches include part of the body "
                       "outline, so this control removes the liver region but not all patient-specific information."
                       if "corners_with_body" in CONTROL_FACTS else "")
        add_table("Table15_shortcut_controls", "Shortcut controls on the grouped split: identical training applied to the full image, "
                  "to the body only (background set to zero) and to the four 32×32 corner patches only, i.e. 8% of the image with the "
                  "center of the slice removed (mean ± SD over seeds). Chance level is 0.20.", pd.DataFrame(control_rows),
                  "Seeds " + ", ".join(str(int(s)) for s in sorted(runs[(runs.protocol == protocol) & runs.stage.str.startswith("C")].seed.unique()))
                  + "; same architecture, optimizer and early stopping as A0." + corner_note)

    baselines_path = R1 / "splits" / "non_deep_baselines.csv"
    if baselines_path.exists():
        base = pd.read_csv(baselines_path)
        base["split"] = base["split"].map(lambda s: PROTOCOL_NAMES[s])
        base["reference classifier"] = base["reference classifier"].str.replace("neighbour", "neighbor")
        base = base.rename(columns={"reference classifier": "Reference classifier", "test accuracy": "Test accuracy",
                                    "test macro F1": "Test macro F1", "test images": "Test images", "split": "Split"})
        base[["Test accuracy", "Test macro F1"]] = base[["Test accuracy", "Test macro F1"]].round(3)
        add_table("Table16_non_deep_baselines", "Learning-free and anatomy-free reference classifiers. Accuracy far above chance "
                  "(0.20) without anatomical information indicates class-specific acquisition or processing cues.", base[["Split", "Reference classifier", "Test accuracy", "Test macro F1", "Test images"]])

    settings = []
    logged = runs[runs.seed == 42].copy()
    logged["per_epoch"] = logged.training_seconds / logged.epochs_run.clip(lower=1)
    backbone = ~logged.stage.str.startswith("A3")  # A3 trains only the small head, so it is not comparable
    typical = logged[backbone].groupby(["protocol", "model"]).per_epoch.median()
    slowed = 0
    for _, r in logged.sort_values(["protocol", "stage", "model"]).iterrows():
        flag = not r.stage.startswith("A3") and r.per_epoch > 3 * typical[(r.protocol, r.model)]
        slowed += int(flag)
        settings.append({"Split": PROTOCOL_NAMES[r.protocol].split(" split")[0], "Stage": r.stage.split("_")[0], "Model": MODEL_NAMES[r.model],
                         "Epochs run": int(r.epochs_run), "Best epoch": int(r.best_epoch),
                         "Training time (min)": f"{r.training_seconds / 60:.1f}" + (" *" if flag else ""), "Device": r.device})
    if settings:
        add_table("Table14_training_log", "Training log (seed 42): epochs run before early stopping, epoch of the selected "
                  "checkpoint (lowest validation loss), and wall-clock time. A3 rows refer to training the head on optimized features.",
                  pd.DataFrame(settings), "Wall-clock times are indicative only: several experiments shared one GPU concurrently"
                  + (f", and {slowed} run(s) marked * took more than three times the median time per epoch of the same model "
                     "because the GPU was shared or throttled (the laptop was running on battery power during one image-level run). "
                     "Timing does not affect the results" if slowed else "") + ". C1/C2 are the shortcut controls (Table 15).")


def confusion_grid(runs: pd.DataFrame, protocol: str, stage: str, fig_id: str, caption: str) -> None:
    part = runs[(runs.protocol == protocol) & (runs.stage == stage) & (runs.seed == 42)]
    if part.empty:
        return
    figure, axes = plt.subplots(2, 3, figsize=(6.5, 5.0))
    classes = sorted(pd.read_csv(R1 / protocol / "split_manifest.csv").label.unique())
    for axis, model in zip(axes.flat, MODELS):
        path = R1 / protocol / stage / "seed42" / model / "confusion_matrix.csv"
        axis.axis("off")
        if not path.exists():
            continue
        axis.axis("on")
        matrix = np.loadtxt(path, delimiter=",", dtype=int)
        acc = np.trace(matrix) / matrix.sum()
        labels = [CLASS_ABBR.get(c, c) for c in classes]
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis, square=True,
                    xticklabels=labels, yticklabels=labels, annot_kws={"fontsize": 8})
        axis.set_title(f"{MODEL_NAMES[model]}\n(accuracy {acc:.3f})", fontsize=8.5)
        position = list(MODELS).index(model)
        axis.set_xlabel("Predicted" if position >= 3 else "")
        axis.set_ylabel("Actual" if position % 3 == 0 else "")
        axis.tick_params(labelsize=8, length=2)
        plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        plt.setp(axis.get_yticklabels(), rotation=0)
    figure.tight_layout()
    add_figure(fig_id, caption + " AS, angiosarcoma; CC, cholangiocarcinoma; HEM, hemangioma; HCC, hepatocellular carcinoma.", figure)


def training_curves(runs: pd.DataFrame) -> None:
    for stage in ("A0_baseline", "A2_enhancement_segmentation"):
        figure, axes = plt.subplots(2, 3, figsize=(6.5, 4.8))
        found = False
        for axis, model in zip(axes.flat, MODELS):
            path = R1 / "grouped" / stage / "seed42" / model / "training_history.csv"
            if not path.exists():
                axis.axis("off")
                continue
            found = True
            history = pd.read_csv(path)
            axis.plot(history.epoch, history.train_loss, label="Train loss", color=PALETTE[0])
            axis.plot(history.epoch, history.validation_loss, label="Validation loss", color=PALETTE[3])
            twin = axis.twinx()
            twin.plot(history.epoch, history.validation_macro_f1, label="Validation macro F1", color=PALETTE[1], linestyle="--")
            twin.set_ylim(0, 1.02)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.set_title(MODEL_NAMES[model], fontsize=10)
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Loss")
        if found:
            from matplotlib.lines import Line2D

            handles = [Line2D([], [], color=PALETTE[0], label="Train loss"), Line2D([], [], color=PALETTE[3], label="Validation loss"),
                       Line2D([], [], color=PALETTE[1], linestyle="--", label="Validation macro F1 (right axis)")]
            figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
            figure.tight_layout(rect=(0, 0, 1, 0.95))
            add_figure(f"FigS_training_curves_{stage.split('_')[0]}", f"Training curves on the grouped split, stage {stage.split('_')[0]}, seed 42.", figure)
        else:
            plt.close(figure)


# --------------------------------------------------------------------------- environment and reproduction
def table_environment() -> None:
    env = json.loads((R1 / "environment.json").read_text(encoding="utf-8"))
    names = {"os": "Operating system", "cpu": "CPU", "ram_gb": "RAM (GB)", "gpu": "GPU", "gpu_memory_gb": "GPU memory (GB)",
             "cuda_runtime": "CUDA runtime", "python": "Python", "torch": "PyTorch", "torchvision": "torchvision", "opencv": "OpenCV",
             "scikit_learn": "scikit-learn", "numpy": "NumPy", "pandas": "pandas", "matplotlib": "Matplotlib", "seaborn": "Seaborn"}
    rows = [{"Component": label, "Specification": env[key]} for key, label in names.items() if key in env]
    add_table("Table02_environment", "Hardware and software used for all revision experiments (recorded automatically at run time).", pd.DataFrame(rows))


def table_reproduction() -> None:
    """What the original submission's numbers correspond to, read from verify_submission.py's output."""
    path = R1 / "audit" / "submission_verification.json"
    if not path.exists():
        return
    v = json.loads(path.read_text(encoding="utf-8"))

    def status(key: str) -> str:
        diff = v.get(key)
        if diff is None:
            return "Not re-run"
        return f"Reproduced exactly (max |Δ| = {diff:.1e})" if diff < 1e-6 else f"Reproduced to within max |Δ| = {diff:.1e}"

    sizes = v["split_sizes"]
    checkpoints = v["table8_checkpoints"]
    matches = all(abs(c["saved_accuracy"] - c["accuracy_with_neutrosophic"]) < 1e-9 for c in checkpoints.values())
    epochs = sorted({c["epochs_in_training_history"] for c in checkpoints.values()})
    device = v.get("table7_device", "gpu")
    rows = [
        {"Item in original submission": "Table 3 split", "Status": "Reproduced exactly" if v["split_identical"] else "Differs",
         "Note": f"Train/validation/test = {sizes['train']:,}/{sizes['validation']:,}/{sizes['test']:,} "
                 "(manuscript printed 1,798/1,800 for validation/test)."},
        {"Item in original submission": "Table 4 / Fig 6 (baseline)",
         "Status": "Not produced by any experiment" if v["table4_values_hard_coded_in_generate_paper"] else "Not found",
         "Note": "Values are typed into generate_paper.py; no code computes them. Replaced by measured A0 results."},
        {"Item in original submission": "Table 5 (enhancement)", "Status": status("table5_enhancement_max_abs_diff"), "Note": ""},
        {"Item in original submission": "Table 6 (segmentation)", "Status": status("table6_segmentation_max_abs_diff"), "Note": ""},
        {"Item in original submission": "Table 7 (feature optimization)", "Status": status("table7_features_max_abs_diff"),
         "Note": f"Re-run on {device.upper()}. Embeddings used neutrosophic inputs; only PCA standardized its input."},
        {"Item in original submission": "Table 8 / Fig 11 ('complete framework')",
         "Status": "Reproduced from saved checkpoints" if matches else "Checkpoints disagree with saved metrics",
         "Note": "Saved accuracies are reproduced only with "
                 + " / ".join(method(k.replace("accuracy_with_", "")) for k in next(iter(checkpoints.values()))
                              if k.startswith("accuracy_with_")
                              and all(abs(c["saved_accuracy"] - c[k]) < 1e-9 for c in checkpoints.values()))
                 + f" preprocessing (no segmentation, no feature optimization); checkpoints trained for "
                 f"{', '.join(map(str, epochs))} epoch(s)."},
        {"Item in original submission": "Fig 7 ('baseline' confusion matrices)", "Status": "Mislabeled",
         "Note": "Shows the Table 8 run, not a baseline."},
    ]
    add_table("TableS1_reproduction_of_submission", "Re-execution of the originally submitted code and outputs "
              "(verify_submission.py).", pd.DataFrame(rows))


# --------------------------------------------------------------------------- Word compilation
def _shade(cell, fill: str) -> None:
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shading)


def display_label(item_id: str) -> str:
    """Table06_enhancement_image_level -> 'Table 6b'; TableS1_x -> 'Table S1'; Fig03_x -> 'Figure 3';
    FigS_training_curves_A0 -> 'Figure S1' (numbered in order of appearance)."""
    import re

    kind = "Table" if item_id.startswith("Table") else "Figure"
    match = re.match(r"(?:Table|Fig)(S?)(\d*)([a-z]?)_", item_id)
    supplementary, number, suffix = match.group(1), match.group(2), match.group(3)
    if supplementary and not number:
        display_label.counter = getattr(display_label, "counter", 0) + 1   # type: ignore[attr-defined]
        number = str(display_label.counter)                                 # type: ignore[attr-defined]
    label = f"{kind} {supplementary}{int(number) if number else ''}"
    return label + (suffix or ("b" if item_id.endswith("_image_level") else ""))


def _repeat_header(table) -> None:
    properties = table.rows[0]._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    properties.append(header)


def write_docx(runs: pd.DataFrame) -> Path:
    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Inches(0.7))
    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10)
    document.add_heading("Revision 1 — tables and figures generated from experiment outputs", level=1)
    done = runs.groupby(["protocol", "stage"]).size().to_dict() if not runs.empty else {}
    document.add_paragraph("Every value below is read from files written by the experiment code (outputs_r1/). "
                           f"Completed runs: {sum(done.values()) if done else 0} "
                           f"({', '.join(f'{p}/{s.split(chr(95))[0]}: {n}' for (p, s), n in sorted(done.items()))}).")
    document.add_heading("Tables", level=2)
    for table_id, caption, frame, note in TABLE_LIST:
        paragraph = document.add_paragraph()
        run = paragraph.add_run(f"{display_label(table_id)}. ")
        run.bold = True
        paragraph.add_run(caption)
        paragraph.add_run(f"  [{table_id}.csv]").font.size = Pt(7)
        table = document.add_table(rows=1, cols=len(frame.columns))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        _repeat_header(table)
        for i, column in enumerate(frame.columns):
            cell = table.rows[0].cells[i]
            cell.text = str(column)
            _shade(cell, "D9E2F3")
            for r in cell.paragraphs[0].runs:
                r.bold = True
                r.font.size = Pt(8.5)
        for _, values in frame.iterrows():
            cells = table.add_row().cells
            for i, value in enumerate(values):
                cells[i].text = "" if pd.isna(value) else str(value)
                for r in cells[i].paragraphs[0].runs:
                    r.font.size = Pt(8.5)
        if note:
            p = document.add_paragraph(note)
            p.runs[0].italic = True
            p.runs[0].font.size = Pt(8.5)
        document.add_paragraph()
    document.add_heading("Figures", level=2)
    usable_height = (section.page_height - section.top_margin - section.bottom_margin) / 914400  # inches
    for figure_id, caption, path in FIGURE_LIST:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True  # never separate a figure from its caption
        width = 8.6 if "workflow" in figure_id or "confusion" in figure_id else 7.2
        with Image.open(path) as image:
            aspect = image.height / image.width
        caption_room = 0.45 + 0.17 * (len(caption) // 140)  # approx. caption lines at 11 pt across the page
        width = min(width, (usable_height - caption_room - 0.3) / aspect)
        paragraph.add_run().add_picture(str(path), width=Inches(width))
        caption_paragraph = document.add_paragraph()
        run = caption_paragraph.add_run(f"{display_label(figure_id)}. ")
        run.bold = True
        caption_paragraph.add_run(caption)
        caption_paragraph.add_run(f"  [{figure_id}.png]").font.size = Pt(7)
    target = ASSETS / "Tables_and_Figures_R1.docx"
    document.save(target)
    return target


def paired_table(runs: pd.DataFrame, protocol: str) -> None:
    """Paired cluster-bootstrap comparison on the same test images, averaged over seeds: every stage against the stage
    before it (its own effect) and the full framework against the baseline."""
    part = runs[(runs.protocol == protocol) & runs.stage.isin(STAGES)]
    present = [s for s in STAGES if s in set(part.stage)]
    if present != STAGES:
        return
    seeds = sorted(set.intersection(*[set(part[part.stage == s].seed) for s in present]))
    pairs = [(STAGES[i - 1], STAGES[i]) for i in range(1, len(STAGES))] + [(STAGES[0], STAGES[-1])]
    target = R1 / protocol / "paired_comparison_steps.csv"
    if target.exists():
        paired = pd.read_csv(target)
    else:
        frames = []
        for reference, candidate in pairs:
            frame = paired_stage_comparison(R1 / protocol, [candidate], reference, MODELS, seeds)
            frames.append(frame.assign(reference=reference))
        paired = pd.concat(frames, ignore_index=True)
        paired.to_csv(target, index=False)
    sel = selection(protocol)
    short = {"A1_enhancement": f"+ {method(sel['enhancement'])}",
             "A2_enhancement_segmentation": f"+ {method(sel['segmentation'])} mask",
             "A3_full_framework": f"+ {method(sel['feature_optimization'])}"}
    rows = []
    for model in MODELS:
        row = {"Model": MODEL_NAMES[model]}
        for reference, candidate in pairs:
            r = paired[(paired.model == model) & (paired.reference == reference) & (paired.stage == candidate)].iloc[0]
            name = "full framework" if reference == STAGES[0] and candidate == STAGES[-1] else short[candidate]
            column = f"{candidate.split('_')[0]} − {reference.split('_')[0]} ({name})"
            row[column] = f"{r.macro_f1_difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
        rows.append(row)
    add_table("Table11b_paired_comparison",
              "Paired stage-by-stage comparison on the grouped split: difference in test macro F1 between consecutive "
              "configurations (the effect of each added stage) and between the full framework and the baseline, on the same "
              f"test images, averaged over {len(seeds)} seeds, with the 95% paired cluster-bootstrap interval "
              f"({int(paired.resamples.iloc[0]):,} resamples of near-duplicate families).", pd.DataFrame(rows),
              "An interval that excludes zero indicates a difference beyond test-sample variability.")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(R1 / "audit" / "image_audit.csv")
    by_class = pd.read_csv(R1 / "audit" / "duplicate_audit_by_class.csv")
    summary = json.loads((R1 / "audit" / "duplicate_audit_summary.json").read_text(encoding="utf-8"))
    leakage = json.loads((R1 / "splits" / "leakage_report.json").read_text(encoding="utf-8"))
    splits = {name: pd.read_csv(R1 / "splits" / f"{name}.csv") for name in ("image_level", "grouped")}
    sel_main = selection("grouped")
    runs = load_runs()

    table_environment()
    figure_and_table_dataset(audit, by_class, summary, splits)
    table_dataset_card(audit, by_class, summary)
    table_duplicates(by_class, summary, leakage)
    figure_duplicates(audit)
    figure_class_samples(audit)
    figure_controls(splits["grouped"])
    if sel_main:
        figure_workflow(sel_main)
        figure_examples(sel_main, splits["grouped"])
        benchmarks("grouped", sel_main, splits["grouped"], primary=True)
    if selection("image_level"):
        benchmarks("image_level", selection("image_level"), splits["image_level"], primary=False)
    if not runs.empty:
        runs.to_csv(TABLES / "all_runs.csv", index=False, encoding="utf-8-sig")
        results(runs, sel_main)
        training_curves(runs)
    table_reproduction()
    # Facts measured while drawing figures, reused verbatim by the manuscript builder.
    (ASSETS / "facts.json").write_text(json.dumps(CONTROL_FACTS, indent=2), encoding="utf-8")
    TABLE_LIST.sort(key=lambda t: t[0])
    FIGURE_LIST.sort(key=lambda f: f[0])
    target = write_docx(runs)
    print(f"{len(TABLE_LIST)} tables, {len(FIGURE_LIST)} figures -> {target}")


if __name__ == "__main__":
    main()
