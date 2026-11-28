"""Label Studio ML Backend for the Krylatskoye holdout pilot."""

import argparse
import json
import re
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from recognizer.context_ocr import ContextOCR


MODEL_VERSION = "PP-OCRv5 · Поиск текста + 20% · live v1"


def prediction(width, height, readings):
    result = []
    for index, reading in enumerate(readings):
        left, top, right, bottom = reading.box
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Invalid OCR box: {reading.box}")
        geometry = {
            "x": 100 * left / width,
            "y": 100 * top / height,
            "width": 100 * (right - left) / width,
            "height": 100 * (bottom - top) / height,
            "rotation": 0,
        }
        shared = dict(id=f"ocr-{index}", to_name="image", original_width=width,
                      original_height=height, image_rotation=0)
        result.extend((
            dict(**shared, from_name="bib_region", type="rectanglelabels",
                 value={**geometry, "rectanglelabels": ["Читаемый номер"]}),
            dict(**shared, from_name="bib_number", type="textarea",
                 value={**geometry, "text": [reading.number]}),
        ))
    return dict(model_version=MODEL_VERSION, result=result)


def create_app(ocr, photos_dir, geometry):
    def health(request):
        return JSONResponse({"status": "UP", "model_class": "ContextOCR"})

    def setup(request):
        return JSONResponse({"model_version": MODEL_VERSION})

    async def predict(request):
        payload = await request.json()
        tasks = payload.get("tasks", [])
        frame_ids = [task["data"].get("frame_id", "") for task in tasks]
        if any(not re.fullmatch(r"[0-9a-f]{32}", frame_id) or frame_id not in geometry
               for frame_id in frame_ids):
            return JSONResponse({"error": "Expected a Krylatskoye holdout frame_id"}, status_code=422)
        results = [
            prediction(*ocr.read(photos_dir / f"{frame_id}.jpg", geometry[frame_id]["plates"]))
            for frame_id in frame_ids
        ]
        return JSONResponse({"results": results})

    return Starlette(routes=[
        Route("/health", health),
        Route("/setup", setup, methods=["POST"]),
        Route("/predict", predict, methods=["POST"]),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos-dir", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19090)
    args = parser.parse_args()
    geometry = json.loads(args.geometry.read_text())
    app = create_app(ContextOCR(args.models_dir), args.photos_dir.resolve(strict=True), geometry)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
