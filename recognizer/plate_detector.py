"""Locate number boards with the archived cyclist and YOLO26n-P2 detectors."""

from hashlib import file_digest
from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms


RIDER_WEIGHTS = "object_detection_yolox_2022nov.onnx"
PLATE_WEIGHTS = "p2.pth"
DETECTOR_HASHES = {
    RIDER_WEIGHTS: "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    PLATE_WEIGHTS: "0176008f4ea415d4def8b77176b9fbaf9a5319e2b3a412eefaf6505820363d34",
}
RIDER_SIZE = 640
PLATE_SIZE = 960
RIDER_THRESHOLD = 0.35
PLATE_THRESHOLD = 0.10
PLATE_PREFILTER = 0.001


def _weight_path(directory: Path, name: str) -> Path:
    path = directory / name
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != DETECTOR_HASHES[name]:
            raise ValueError(f"Unexpected detector weights: {name}")
    return path


def _rider_windows(people, bikes, width, height):
    windows = []
    for left, top, right, bottom in people:
        pw, ph = right - left, bottom - top
        support = (left - 0.55 * pw, top + 0.28 * ph, right + 0.55 * pw, bottom + 0.60 * ph)
        candidates = []
        for bike in bikes:
            x1, y1, x2, y2 = bike
            overlap = max(0, min(support[2], x2) - max(support[0], x1)) * max(
                0, min(support[3], y2) - max(support[1], y1)
            )
            candidates.append((overlap / ((x2 - x1) * (y2 - y1)), bike))
        crop = (
            max(0, floor(left - 0.45 * pw)), max(0, floor(top - 0.13 * ph)),
            min(width, ceil(right + 0.45 * pw)), min(height, ceil(bottom + 0.4 * ph)),
        )
        if candidates:
            overlap, (x1, y1, x2, y2) = max(candidates)
            if overlap >= 0.45:
                crop = (min(crop[0], x1), min(crop[1], y1), max(crop[2], x2), max(crop[3], y2))
        if crop not in windows:
            windows.append(crop)
    return windows or [(0, 0, width, height)]


class PlateDetector:
    def __init__(self, weights_dir: Path):
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import DetectionModel

        rider_path = _weight_path(weights_dir, RIDER_WEIGHTS)
        plate_path = _weight_path(weights_dir, PLATE_WEIGHTS)
        cv2.setNumThreads(3)
        torch.set_num_threads(3)
        torch.set_num_interop_threads(1)
        self.rider = cv2.dnn.readNetFromONNX(str(rider_path))
        self.rider.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.rider.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.plate = DetectionModel("yolo26n-p2.yaml", nc=1, verbose=False).eval()
        self.plate.args = get_cfg(overrides={"epochs": 24})
        self.plate.end2end = False
        self.plate.load_state_dict(torch.load(plate_path, map_location="cpu", weights_only=True))
        if self.plate.model[-1].stride.tolist() != [4, 8, 16, 32]:
            raise RuntimeError("Unexpected YOLO26n-P2 strides")

    def _riders(self, rgb):
        height, width = rgb.shape[:2]
        scale = RIDER_SIZE / max(height, width)
        scaled_width, scaled_height = max(1, int(width * scale)), max(1, int(height * scale))
        padded = np.full((RIDER_SIZE, RIDER_SIZE, 3), 114, np.float32)
        padded[:scaled_height, :scaled_width] = cv2.resize(
            rgb, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR
        )
        self.rider.setInput(cv2.dnn.blobFromImage(padded))
        predictions = self.rider.forward()[0]
        candidates = []
        offset = 0
        for stride in (8, 16, 32):
            size = RIDER_SIZE // stride
            rows = predictions[offset:offset + size**2]
            offset += len(rows)
            classes = np.argmax(rows[:, 5:], axis=1)
            scores = rows[:, 4] * rows[np.arange(len(rows)), 5 + classes]
            indices = np.flatnonzero((classes < 2) & (scores >= RIDER_THRESHOLD))
            grid = np.column_stack((indices % size, indices // size))
            centers = (rows[indices, :2] + grid) * stride
            dimensions = np.exp(rows[indices, 2:4]) * stride
            candidates.extend(zip(
                classes[indices].tolist(), scores[indices].tolist(),
                np.column_stack((centers - dimensions / 2, dimensions)).tolist(), strict=True,
            ))

        people, bikes = [], []
        for kind, found in enumerate((people, bikes)):
            rects = [box for label, _, box in candidates if label == kind]
            scores = [score for label, score, _ in candidates if label == kind]
            for index in cv2.dnn.NMSBoxes(rects, scores, RIDER_THRESHOLD, 0.5):
                x, y, w, h = rects[index]
                left, top = max(0, floor(x / scale)), max(0, floor(y / scale))
                right, bottom = min(width, ceil((x + w) / scale)), min(height, ceil((y + h) / scale))
                if left < right and top < bottom:
                    found.append((left, top, right, bottom))
        return people, bikes

    def _crop_boxes(self, rgb, window):
        x, y, right, bottom = window
        pixels = rgb[y:bottom, x:right, ::-1]
        height, width = pixels.shape[:2]
        ratio = PLATE_SIZE / max(width, height)
        scaled_width, scaled_height = max(1, int(width * ratio)), max(1, int(height * ratio))
        padded = np.full((PLATE_SIZE, PLATE_SIZE, 3), 114, np.uint8)
        padded[:scaled_height, :scaled_width] = cv2.resize(
            pixels, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR
        )
        tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1)))[None].float()
        output = self.plate(tensor[:, [2, 1, 0]] / 255.0)[0]
        if output.ndim != 3 or output.shape[1] != 5:
            raise RuntimeError(f"Unexpected YOLO26n-P2 output shape: {output.shape}")
        raw = output.transpose(1, 2)[0]
        values = raw[raw[:, 4] >= PLATE_PREFILTER].clone()
        values[:, [0, 2]] /= scaled_width / width
        values[:, [1, 3]] /= scaled_height / height
        cx, cy = values[:, 0], values[:, 1]
        values = values[(cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)]
        left = (values[:, 0] - values[:, 2] / 2).clamp(0, width)
        right = (values[:, 0] + values[:, 2] / 2).clamp(0, width)
        top = (values[:, 1] - values[:, 3] / 2).clamp(0, height)
        bottom = (values[:, 1] + values[:, 3] / 2).clamp(0, height)
        # Preserve the original merge arithmetic, including its float32 rounding.
        values[:, 0] = (left + right) / 2 + x
        values[:, 1] = (top + bottom) / 2 + y
        values[:, 2] = right - left
        values[:, 3] = bottom - top
        return values

    @torch.inference_mode()
    def detect(self, image):
        rgb = np.asarray(image)
        width, height = image.size
        windows = _rider_windows(*self._riders(rgb), width, height)
        candidates = torch.cat([self._crop_boxes(rgb, window) for window in windows])
        half_extent = candidates[:, 2:4] / 2
        centers = candidates[:, :2]
        boxes = torch.cat((centers - half_extent, centers + half_extent), dim=1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
        valid = ((boxes[:, 2:] - boxes[:, :2]) >= 2).all(dim=1)
        boxes, scores = boxes[valid], candidates[valid, 4]
        kept = nms(boxes, scores, 0.45)[:100]
        plates = [
            {"box": [round(float(coord), 4) for coord in boxes[index]], "score": float(scores[index])}
            for index in kept if scores[index] >= PLATE_THRESHOLD
        ]
        return {"windows": windows, "plates": plates}
