"""Run PP-OCRv5, evaluate the frozen helmet holdout, and publish to Label Studio."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from recognizer.holdout_metrics import evaluate
from recognizer.label_studio_sync import LabelStudio, publish


ROOT = Path(__file__).resolve().parent.parent
HOLDOUT = ROOT / "datasets" / "krylatskoye-helmet-100"
ALGORITHM = "PP-OCRv5-context20"
DETECTION_ALGORITHM = "YOLOX-YOLO26nP2-PP-OCRv5-context20"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def structure_digest(value):
    packed = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(packed).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Hard-link the finished file into place so an existing run cannot be overwritten.
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8") as temporary:
        json.dump(value, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
        temporary.flush()
        os.link(temporary.name, path)


def run(args):
    from recognizer.context_ocr import ContextOCR, MODEL_HASHES

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", args.run_id):
        raise ValueError("run ID must contain 1–80 letters, digits, dots, underscores or hyphens")
    output = args.output_dir / args.run_id / "predictions.json"
    if output.exists():
        raise FileExistsError(output)
    manifest_path = args.holdout / "manifest.json"
    geometry_path = args.holdout / "geometry.json"
    manifest = read_json(manifest_path)
    frame_ids = [frame["frame_id"] for frame in manifest["frames"]]
    if len(frame_ids) != len(set(frame_ids)):
        raise ValueError("Manifest must have unique frame IDs")
    geometry = {} if args.detector_models_dir else read_json(geometry_path)
    if not args.detector_models_dir and set(frame_ids) != set(geometry):
        raise ValueError("Manifest and geometry must have the same frame IDs")
    photos_dir = args.photos_dir.resolve(strict=True)
    photos = {}
    for frame in manifest["frames"]:
        photo = (photos_dir / frame["path"]).resolve(strict=True)
        if not photo.is_relative_to(photos_dir) or digest(photo) != frame["sha256"]:
            raise ValueError(f"Unexpected photo contents or path: {frame['path']}")
        photos[frame["frame_id"]] = photo

    source_files = ("context_ocr.py", "holdout.py", "holdout_metrics.py", "ocr_config.json")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    package_names = ("rapidocr", "onnxruntime", "pillow", "numpy")
    model_hashes = MODEL_HASHES
    detector = None
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    if args.detector_models_dir:
        from recognizer.jpeg_pipeline import recognize
        from recognizer.plate_detector import (
            DETECTOR_HASHES, PLATE_THRESHOLD, RIDER_THRESHOLD, PlateDetector,
        )

        source_files += ("jpeg_pipeline.py", "plate_detector.py")
        package_names += ("torch", "torchvision", "ultralytics", "opencv-python")
        model_hashes = {**MODEL_HASHES, **DETECTOR_HASHES}
        detector = PlateDetector(args.detector_models_dir)
    source_hashes = {name: digest(ROOT / "recognizer" / name) for name in source_files}
    engine = ContextOCR(args.models_dir)
    frames = {}
    for frame in manifest["frames"]:
        frame_id = frame["frame_id"]
        tick = perf_counter()
        if detector:
            result = recognize(photos[frame_id], detector, engine)
            geometry[frame_id] = result.pop("geometry")
        else:
            width, height, readings = engine.read(photos[frame_id], geometry[frame_id]["plates"])
            result = {"width": width, "height": height, "readings": [asdict(r) for r in readings]}
        width, height = result["width"], result["height"]
        if (width, height) != (frame["width"], frame["height"]):
            raise ValueError(f"Photo dimensions differ from manifest: {frame['path']}")
        frames[frame_id] = {
            "filename": frame["filename"],
            **result,
            "elapsed_ms": round((perf_counter() - tick) * 1000, 3),
        }
    document = {
        "schema_version": 1,
        "run_id": args.run_id,
        "algorithm": DETECTION_ALGORITHM if detector else ALGORITHM,
        "git_revision": revision,
        "source_sha256": source_hashes,
        "package_versions": {name: version(name) for name in package_names},
        "model_sha256": model_hashes,
        "dataset_id": manifest["dataset_id"],
        "manifest_sha256": digest(manifest_path),
        "geometry_sha256": structure_digest(geometry) if detector else digest(geometry_path),
        "parameters": {"crop_padding_per_side": 0.20, "min_confidence": 0.50},
        "started_at": started,
        "elapsed_ms": round((perf_counter() - start) * 1000, 3),
        "frames": frames,
    }
    if detector:
        document["geometry"] = geometry
        document["parameters"].update(rider_threshold=RIDER_THRESHOLD, plate_threshold=PLATE_THRESHOLD)
    write_json(output, document)
    print(f"{len(frames)} frames, {sum(len(f['readings']) for f in frames.values())} readings → {output}")


def score(args):
    run_document = read_json(args.predictions)
    manifest_path = args.holdout / "manifest.json"
    geometry_path = args.holdout / "geometry.json"
    reference_path = args.holdout / "reference.json"
    if run_document["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Run was produced using a different manifest")
    if "geometry" in run_document:
        geometry = run_document["geometry"]
        geometry_checksum = structure_digest(geometry)
    else:
        geometry = read_json(geometry_path)
        geometry_checksum = digest(geometry_path)
    if run_document["geometry_sha256"] != geometry_checksum:
        raise ValueError("Run geometry does not match its checksum")
    reference = read_json(reference_path)
    report = evaluate(run_document, reference, geometry)
    report["predictions_sha256"] = digest(args.predictions)
    report["reference_sha256"] = digest(reference_path)
    write_json(args.output, report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--run-id", required=True)
    runner.add_argument("--photos-dir", type=Path, required=True)
    runner.add_argument("--models-dir", type=Path, required=True)
    runner.add_argument("--detector-models-dir", type=Path, help="Compute geometry from JPEGs")
    runner.add_argument("--holdout", type=Path, default=HOLDOUT)
    runner.add_argument("--output-dir", type=Path, default=ROOT / "runs")
    runner.set_defaults(handler=run)
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--predictions", type=Path, required=True)
    evaluator.add_argument("--holdout", type=Path, default=HOLDOUT)
    evaluator.add_argument("--output", type=Path, required=True)
    evaluator.set_defaults(handler=score)
    uploader = commands.add_parser("publish")
    uploader.add_argument("--predictions", type=Path, required=True)
    uploader.add_argument("--project", type=int, required=True)
    uploader.add_argument("--url", default="http://127.0.0.1:18080")
    uploader.set_defaults(handler=publish_command)
    args = parser.parse_args()
    args.handler(args)


def publish_command(args):
    token = os.environ.get("LABEL_STUDIO_TOKEN")
    if not token:
        raise SystemExit("Set LABEL_STUDIO_TOKEN to a full Authorization value (Bearer … or Token …)")
    result = publish(LabelStudio(args.url, token).request, args.project, read_json(args.predictions))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
