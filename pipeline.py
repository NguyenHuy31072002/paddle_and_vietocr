"""
Vietnamese OCR Pipeline: PaddleOCR (text detection) + VietOCR (text recognition)

PaddleOCR detects text line regions, VietOCR recognizes Vietnamese text.
"""

import os
import sys
import json
import logging
from pathlib import Path

# Ensure cuDNN is found from conda env
_conda_prefix = os.environ.get("CONDA_PREFIX", "")
if _conda_prefix:
    _lib_path = os.path.join(_conda_prefix, "lib")
    _ld = os.environ.get("LD_LIBRARY_PATH", "")
    if _lib_path not in _ld:
        os.environ["LD_LIBRARY_PATH"] = f"{_lib_path}:{_ld}" if _ld else _lib_path

import cv2
import numpy as np
import torch
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def get_detector(use_gpu=False):
    """Initialize PaddleOCR text detector (detection only, no recognition)."""
    from paddleocr import PaddleOCR

    detector = PaddleOCR(
        use_angle_cls=False,
        lang="vi",
        use_gpu=use_gpu,
        enable_mkldnn=False,
        rec=False,
        show_log=False,
    )
    return detector


def get_recognizer(device="cuda"):
    """Initialize VietOCR recognizer with vgg_transformer model."""
    from vietocr.tool.predictor import Predictor
    from vietocr.tool.config import Cfg

    config = Cfg.load_config_from_name("vgg_transformer")
    config["cnn"]["pretrained"] = False
    config["device"] = device if device == "cuda" and torch.cuda.is_available() else "cpu"
    predictor = Predictor(config)
    return predictor


def order_points(pts):
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(diff)], pts[np.argmax(s)], pts[np.argmax(diff)]],
        dtype=np.float32,
    )


def crop_text_region(image: np.ndarray, polygon) -> Image.Image:
    """Crop and perspective-transform a text region from the image."""
    pts = order_points(polygon)
    tl, tr, br, bl = pts

    width_top = np.linalg.norm(tr - tl)
    width_bot = np.linalg.norm(br - bl)
    max_w = max(int(width_top), int(width_bot))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    max_h = max(int(height_left), int(height_right))

    if max_w == 0 or max_h == 0:
        return None

    dst = np.array([[0, 0], [max_w, 0], [max_w, max_h], [0, max_h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(image, M, (max_w, max_h))

    return Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))


def detect_lines(detector, image_path: str):
    """
    Run PaddleOCR text detection. Returns list of 4-point polygons (line-level).
    """
    result = detector.ocr(image_path, rec=False, cls=False)
    if not result or not result[0]:
        return []
    # Sort top-to-bottom by y-center
    lines = sorted(result[0], key=lambda box: np.mean([p[1] for p in box]))
    return [np.array(box, dtype=np.float32) for box in lines]


def process_image(detector, recognizer, image: np.ndarray, image_path: str, output_dir: str = None):
    """
    Core processing: PaddleOCR detect lines → crop → VietOCR recognize.
    Returns list of {text, confidence, bbox}.
    """
    lines = detect_lines(detector, image_path)
    logger.info("Detected %d text lines", len(lines))

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    results = []
    for i, polygon in enumerate(lines):
        cropped = crop_text_region(image, polygon)
        if cropped is None:
            continue

        if output_dir:
            cropped.save(os.path.join(output_dir, f"line_{i:04d}.png"))

        text, confidence = recognizer.predict(cropped, return_prob=True)

        results.append({
            "text": text,
            "confidence": float(confidence),
            "bbox": polygon.tolist(),
        })
        logger.info("  [%d] %.2f | %s", i, confidence, text)

    return results


def _extract_line_metrics(results):
    """Extract spatial metrics from OCR results."""
    lines = []
    for r in results:
        pts = np.array(r["bbox"])
        x_min = float(pts[:, 0].min())
        x_max = float(pts[:, 0].max())
        y_min = float(pts[:, 1].min())
        y_max = float(pts[:, 1].max())
        lines.append({
            "text": r["text"].strip(),
            "confidence": r["confidence"],
            "x_min": x_min, "x_max": x_max,
            "y_min": y_min, "y_max": y_max,
            "height": y_max - y_min,
            "x_center": (x_min + x_max) / 2,
            "width": x_max - x_min,
        })
    lines.sort(key=lambda l: (l["y_min"], l["x_min"]))
    return lines


def _cluster_values(values, threshold):
    """Cluster 1D values into groups where consecutive values differ by <= threshold."""
    if not values:
        return []
    sorted_vals = sorted(set(values))
    clusters = [[sorted_vals[0]]]
    for v in sorted_vals[1:]:
        if v - clusters[-1][-1] <= threshold:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    # Return cluster centers
    return [np.mean(c) for c in clusters]


def _detect_table_region(lines, median_h):
    """
    Detect lines that form a table structure.

    A table region is identified when multiple lines on the same y-level
    have distinct x-positions (columns), and this pattern repeats across
    multiple y-levels (rows).

    Returns (table_lines, non_table_lines) where table_lines is a list of
    lists (rows), each containing line dicts sorted by x_min.
    """
    if len(lines) < 4:
        return [], lines

    # Group lines by y-center into rows (lines within median_h of each other)
    y_centers = [l["y_min"] + l["height"] / 2 for l in lines]
    row_centers = _cluster_values(y_centers, median_h * 0.7)

    # Assign each line to a row
    rows = {rc: [] for rc in row_centers}
    for line in lines:
        yc = line["y_min"] + line["height"] / 2
        closest = min(row_centers, key=lambda rc: abs(rc - yc))
        if abs(closest - yc) <= median_h:
            rows[closest].append(line)

    # Sort each row by x_min
    for rc in rows:
        rows[rc].sort(key=lambda l: l["x_min"])

    # Find rows with multiple cells (potential table rows)
    multi_cell_rows = {rc: cells for rc, cells in rows.items() if len(cells) >= 2}

    if len(multi_cell_rows) < 2:
        return [], lines

    # Check column alignment: x_min values of cells across rows should cluster
    # Collect all x_min values from multi-cell rows
    all_x_mins = []
    for cells in multi_cell_rows.values():
        all_x_mins.extend([c["x_min"] for c in cells])

    col_centers = _cluster_values(all_x_mins, median_h * 2)

    if len(col_centers) < 2:
        return [], lines

    # A table needs: consistent column count across rows
    # Count how many rows have cells matching the detected columns
    table_row_centers = []
    for rc in sorted(multi_cell_rows.keys()):
        cells = multi_cell_rows[rc]
        # Check if cells align with detected columns
        matched_cols = set()
        for cell in cells:
            for ci, cc in enumerate(col_centers):
                if abs(cell["x_min"] - cc) <= median_h * 2:
                    matched_cols.add(ci)
        # Row is part of table if it covers at least 2 columns
        if len(matched_cols) >= 2:
            table_row_centers.append(rc)

    # Need at least 2 rows to form a table
    if len(table_row_centers) < 2:
        return [], lines

    # Check rows are consecutive (no big vertical gaps)
    sorted_trc = sorted(table_row_centers)
    consecutive_rows = [sorted_trc[0]]
    for j in range(1, len(sorted_trc)):
        gap = sorted_trc[j] - sorted_trc[j - 1]
        if gap < median_h * 4:
            consecutive_rows.append(sorted_trc[j])
        else:
            if len(consecutive_rows) >= 2:
                break
            consecutive_rows = [sorted_trc[j]]

    if len(consecutive_rows) < 2:
        return [], lines

    # Collect table lines and non-table lines
    table_line_ids = set()
    table_rows = []
    for rc in consecutive_rows:
        row_cells = rows[rc]
        table_rows.append(row_cells)
        for cell in row_cells:
            table_line_ids.add(id(cell))

    non_table = [l for l in lines if id(l) not in table_line_ids]
    return table_rows, non_table


def _table_to_markdown(table_rows, col_centers, median_h):
    """Convert table rows into markdown table format."""
    if not table_rows:
        return ""

    # Determine columns from all cells
    all_x_mins = []
    for row in table_rows:
        all_x_mins.extend([c["x_min"] for c in row])
    col_centers = _cluster_values(all_x_mins, median_h * 2)
    num_cols = len(col_centers)

    # Build grid: assign each cell to nearest column
    grid = []
    for row in table_rows:
        grid_row = [""] * num_cols
        for cell in row:
            best_col = min(range(num_cols), key=lambda ci: abs(cell["x_min"] - col_centers[ci]))
            if grid_row[best_col]:
                grid_row[best_col] += " " + cell["text"]
            else:
                grid_row[best_col] = cell["text"]
        grid.append(grid_row)

    if not grid:
        return ""

    # Build markdown table
    md_lines = []
    # Header row
    md_lines.append("| " + " | ".join(grid[0]) + " |")
    md_lines.append("| " + " | ".join(["---"] * num_cols) + " |")
    # Data rows
    for row in grid[1:]:
        md_lines.append("| " + " | ".join(row) + " |")

    return "\n".join(md_lines)


def results_to_markdown(results, image_width=None):
    """
    Convert OCR results to structured markdown, preserving original layout.

    Detects headings, paragraphs, lists, and tables.
    """
    import re

    if not results:
        return ""

    lines = _extract_line_metrics(results)
    if not lines:
        return ""

    # Compute body-text median height
    heights = sorted([l["height"] for l in lines])
    body_heights = heights[:max(1, int(len(heights) * 0.6))]
    median_h = float(np.median(body_heights))

    # Detect table regions first
    table_rows, remaining_lines = _detect_table_region(lines, median_h)

    # Determine table y-range for correct placement in output
    table_y_min = None
    table_y_max = None
    if table_rows:
        table_y_min = min(c["y_min"] for row in table_rows for c in row)
        table_y_max = max(c["y_max"] for row in table_rows for c in row)

    # Pre-compute columns for table markdown
    table_md = ""
    if table_rows:
        all_x_mins = []
        for row in table_rows:
            all_x_mins.extend([c["x_min"] for c in row])
        col_centers = _cluster_values(all_x_mins, median_h * 2)
        table_md = _table_to_markdown(table_rows, col_centers, median_h)

    # Classify remaining lines
    remaining_lines.sort(key=lambda l: l["y_min"])

    gaps = []
    for i in range(1, len(remaining_lines)):
        gap = remaining_lines[i]["y_min"] - remaining_lines[i - 1]["y_max"]
        gaps.append(gap)
    median_gap = float(np.median(gaps)) if gaps else median_h

    x_mins = [l["x_min"] for l in remaining_lines]
    base_x = float(np.percentile(x_mins, 25)) if len(x_mins) >= 4 else (min(x_mins) if x_mins else 0)

    bullet_pattern = re.compile(r"^[\-\•\*\+\>\»]\s+|^\d+[\.\)]\s+|^[a-zA-Z][\.\)]\s+")

    for line in remaining_lines:
        ratio = line["height"] / median_h if median_h > 0 else 1
        if ratio >= 2.0:
            line["type"] = "heading"
            line["level"] = 1
        elif ratio >= 1.2:
            line["type"] = "heading"
            line["level"] = 2
        elif bullet_pattern.match(line["text"]):
            line["type"] = "list"
        else:
            line["type"] = "body"
        line["indented"] = line["x_min"] > base_x + median_h * 0.8

    # Build markdown, inserting table at correct position
    md_parts = []
    table_inserted = False
    i = 0

    while i < len(remaining_lines):
        line = remaining_lines[i]

        # Insert table before lines that come after the table region
        if table_md and not table_inserted and table_y_min is not None:
            if line["y_min"] > table_y_max:
                md_parts.append(f"\n{table_md}\n")
                table_inserted = True

        if line["type"] == "heading":
            prefix = "#" * line.get("level", 2)
            md_parts.append(f"\n{prefix} {line['text']}\n")
            i += 1

        elif line["type"] == "list":
            md_parts.append("")
            while i < len(remaining_lines) and remaining_lines[i]["type"] == "list":
                text = remaining_lines[i]["text"]
                cleaned = bullet_pattern.sub("", text)
                md_parts.append(f"- {cleaned}")
                i += 1
            md_parts.append("")

        else:
            para_lines = [line["text"]]
            i += 1
            while i < len(remaining_lines):
                next_line = remaining_lines[i]
                gap = next_line["y_min"] - remaining_lines[i - 1]["y_max"]

                if gap > median_gap * 2.0:
                    break
                if next_line["type"] != "body":
                    break
                if abs(next_line["x_min"] - line["x_min"]) > median_h * 3:
                    break
                # Don't merge across table boundary
                if table_y_min and next_line["y_min"] > table_y_min and line["y_max"] < table_y_min:
                    break

                para_lines.append(next_line["text"])
                i += 1

            paragraph = " ".join(para_lines)
            if line.get("indented"):
                md_parts.append(f"\n> {paragraph}\n")
            else:
                md_parts.append(f"\n{paragraph}\n")

    # Insert table at end if not yet inserted
    if table_md and not table_inserted:
        md_parts.append(f"\n{table_md}\n")

    return "\n".join(md_parts).strip() + "\n"


def run_pipeline(image_path: str, device: str = "cuda", output_dir: str = None):
    """Run the full OCR pipeline on a single image."""
    image_path = str(Path(image_path).resolve())
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    detector = get_detector(use_gpu=(device == "cuda"))
    recognizer = get_recognizer(device)

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    return process_image(detector, recognizer, image, image_path, output_dir)


def run_pipeline_bytes(image_bytes: bytes, detector, recognizer, output_dir: str = None):
    """Run pipeline from raw image bytes (for API use)."""
    import tempfile

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode image from bytes")

    # PaddleOCR needs a file path, write temp file
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        cv2.imwrite(f.name, image)
        tmp_path = f.name

    try:
        return process_image(detector, recognizer, image, tmp_path, output_dir)
    finally:
        os.unlink(tmp_path)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Vietnamese OCR: PaddleOCR + VietOCR")
    parser.add_argument("images", nargs="+", help="Input image path(s)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--output-dir", "-o", default=None, help="Save cropped line images")
    parser.add_argument("--json", action="store_true", help="Output JSON format")
    args = parser.parse_args()

    detector = get_detector(use_gpu=(args.device == "cuda"))
    recognizer = get_recognizer(args.device)

    for image_path in args.images:
        image_path = str(Path(image_path).resolve())
        image = cv2.imread(image_path)
        if image is None:
            logger.warning("Cannot read: %s", image_path)
            continue

        out_dir = None
        if args.output_dir:
            out_dir = os.path.join(args.output_dir, Path(image_path).stem)

        results = process_image(detector, recognizer, image, image_path, out_dir)

        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
        else:
            print(f"\n{'='*60}")
            print(f"{image_path}")
            print(f"{'='*60}")
            for r in results:
                print(f"  [{r['confidence']:.2f}] {r['text']}")


if __name__ == "__main__":
    main()
