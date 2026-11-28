"""Read numbers from JPEG files using the cyclist, board, and OCR models."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from PIL import Image


def recognize(photo, detector, ocr):
    with Image.open(photo) as source:
        image = source.convert("RGB")
    tick = perf_counter()
    geometry = detector.detect(image)
    detector_ms = round((perf_counter() - tick) * 1000, 3)
    tick = perf_counter()
    readings = ocr.read_image(image, geometry["plates"])
    ocr_ms = round((perf_counter() - tick) * 1000, 3)
    return {
        "width": image.width,
        "height": image.height,
        "geometry": geometry,
        "detector_ms": detector_ms,
        "ocr_ms": ocr_ms,
        "readings": [asdict(reading) for reading in readings],
    }


def main():
    from recognizer.context_ocr import ContextOCR
    from recognizer.plate_detector import PlateDetector

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector-models-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True, help="OCR model directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    detector = PlateDetector(args.detector_models_dir)
    ocr = ContextOCR(args.models_dir)
    results = [{"photo": str(photo), **recognize(photo, detector, ocr)} for photo in args.photos]
    with args.output.open("x", encoding="utf-8") as writer:
        json.dump(results, writer, ensure_ascii=False, indent=2)
        writer.write("\n")


if __name__ == "__main__":
    main()
