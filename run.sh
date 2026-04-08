#!/bin/bash
# Vietnamese OCR Pipeline launcher
# Activates conda env + sets GPU libraries + runs command

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Activate conda
eval "$(conda shell.bash hook)"
conda activate paddle_ocr

# cuDNN for PaddlePaddle GPU
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

cd "$SCRIPT_DIR"

if [ "$1" = "server" ]; then
    shift
    echo "Starting OCR API server..."
    python server.py "$@"
elif [ "$1" = "ocr" ]; then
    shift
    python pipeline.py "$@"
else
    echo "Usage:"
    echo "  ./run.sh server [--port 8899] [--device cuda]   # Start FastAPI server"
    echo "  ./run.sh ocr image.png [--json] [--device cuda] # Run OCR on image(s)"
fi
