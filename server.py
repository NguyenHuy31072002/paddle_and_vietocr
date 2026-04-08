"""
FastAPI server for Vietnamese OCR pipeline (PaddleOCR + VietOCR).

Usage:
    python server.py                     # CPU paddle + GPU vietocr, port 8000
    python server.py --device cpu        # all CPU
    python server.py --port 9000         # custom port
"""

import io
import logging
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse, PlainTextResponse

from pipeline import (
    get_detector, get_recognizer, run_pipeline_bytes, results_to_markdown,
    _extract_line_metrics, _detect_table_region,
)

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

logger = logging.getLogger(__name__)

models = {}


def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


args = parse_args()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading OCR models (device=%s)...", args.device)
    t0 = time.time()
    models["detector"] = get_detector(use_gpu=(args.device == "cuda"))
    models["recognizer"] = get_recognizer(args.device)
    logger.info("Models loaded in %.1fs", time.time() - t0)
    yield
    models.clear()


app = FastAPI(
    title="Vietnamese OCR API",
    description="PaddleOCR (detection) + VietOCR (recognition)",
    lifespan=lifespan,
)


@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    """
    Upload an image, get OCR results.

    Returns JSON with list of detected text lines:
    - text: recognized Vietnamese text
    - confidence: recognition confidence
    - bbox: 4-point polygon [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image (image/png, image/jpeg, etc.)")

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(400, "Empty file")

    t0 = time.time()
    results = run_pipeline_bytes(
        image_bytes,
        models["detector"],
        models["recognizer"],
    )
    elapsed = time.time() - t0

    return {
        "filename": file.filename,
        "elapsed_seconds": round(elapsed, 3),
        "num_lines": len(results),
        "lines": results,
    }


@app.post("/preview")
async def preview(file: UploadFile = File(...)):
    """
    Upload an image, get back the image with red bounding boxes
    and recognized text drawn on it.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(400, "Empty file")

    # Decode image
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Cannot decode image")

    # Run OCR
    results = run_pipeline_bytes(
        image_bytes,
        models["detector"],
        models["recognizer"],
    )

    # Classify: detect table vs non-table
    line_metrics = _extract_line_metrics(results)
    heights = sorted([l["height"] for l in line_metrics])
    body_heights = heights[:max(1, int(len(heights) * 0.6))]
    median_h = float(np.median(body_heights)) if body_heights else 20.0

    table_rows, _ = _detect_table_region(line_metrics, median_h)

    table_bboxes = set()
    for row in table_rows:
        for cell in row:
            table_bboxes.add((round(cell["x_min"]), round(cell["y_min"]),
                              round(cell["x_max"]), round(cell["y_max"])))

    # Table outer frame
    table_region = None
    if table_rows:
        tx1 = min(c["x_min"] for row in table_rows for c in row)
        ty1 = min(c["y_min"] for row in table_rows for c in row)
        tx2 = max(c["x_max"] for row in table_rows for c in row)
        ty2 = max(c["y_max"] for row in table_rows for c in row)
        table_region = (int(tx1), int(ty1), int(tx2), int(ty2))

    # Colors (BGR)
    RED = (0, 0, 255)
    ORANGE = (0, 140, 255)
    BLUE = (255, 120, 0)

    # Draw thin boxes only, no text labels
    for r in results:
        pts_raw = np.array(r["bbox"])
        key = (round(float(pts_raw[:, 0].min())), round(float(pts_raw[:, 1].min())),
               round(float(pts_raw[:, 0].max())), round(float(pts_raw[:, 1].max())))
        pts = pts_raw.astype(np.int32)

        if key in table_bboxes:
            cv2.polylines(image, [pts], True, ORANGE, 1)
        else:
            cv2.polylines(image, [pts], True, RED, 1)

    # Table outer frame
    if table_region:
        pad = 4
        tx1, ty1, tx2, ty2 = table_region
        cv2.rectangle(image, (tx1 - pad, ty1 - pad), (tx2 + pad, ty2 + pad), BLUE, 2)

    # Encode to PNG
    _, buf = cv2.imencode(".png", image)
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/png")


@app.post("/markdown")
async def markdown(file: UploadFile = File(...)):
    """
    Upload an image, get back structured markdown preserving original layout.

    Detects headings, paragraphs, lists, and indentation from the document image.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(400, "Empty file")

    # Get image width for layout analysis
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Cannot decode image")
    img_w = image.shape[1]

    t0 = time.time()
    results = run_pipeline_bytes(
        image_bytes,
        models["detector"],
        models["recognizer"],
    )
    md = results_to_markdown(results, image_width=img_w)
    elapsed = time.time() - t0

    return PlainTextResponse(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"X-Elapsed-Seconds": str(round(elapsed, 3))},
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "models_loaded": bool(models),
        "device": args.device,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)
