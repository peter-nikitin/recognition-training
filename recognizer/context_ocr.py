"""PP-OCRv5 text detection and recognition in headgear crops with 20% padding."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import onnxruntime
from PIL import Image
from rapidocr import RapidOCR
from rapidocr.ch_ppocr_rec import TextRecInput
from rapidocr.utils.process_img import apply_vertical_padding, map_boxes_to_original


MODEL_HASHES = {
    "ch_PP-OCRv5_det_mobile.onnx": "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    "ch_PP-OCRv5_rec_mobile.onnx": "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5",
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx": "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    "dictionary.txt": "17665d27ed39f0deb82007859992d626d3105d0ee4578c120b7c72138dc04d05",
}


@dataclass(frozen=True)
class Reading:
    number: str
    box: tuple[float, float, float, float]
    score: float
    proposal_index: int


def crop_bounds(box, width, height, padding=0):
    left, top, right, bottom = box
    horizontal = (right - left) * padding
    vertical = (bottom - top) * padding
    return (
        max(0, floor(left - horizontal)),
        max(0, floor(top - vertical)),
        min(width, ceil(right + horizontal)),
        min(height, ceil(bottom + vertical)),
    )


class ContextOCR:
    def __init__(self, models_dir: Path):
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
        onnxruntime.disable_telemetry_events()
        config = json.loads(Path(__file__).with_name("ocr_config.json").read_text())
        for section, key in (
            ("Det", "model_path"),
            ("Cls", "model_path"),
            ("Rec", "model_path"),
            ("Rec", "rec_keys_path"),
        ):
            name = config[section][key]
            path = (models_dir / name).resolve(strict=True)
            if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_HASHES[name]:
                raise ValueError(f"Unexpected OCR model contents: {name}")
            config[section][key] = str(path)
        with NamedTemporaryFile("w", suffix=".yaml") as config_file:
            json.dump(config, config_file)
            config_file.flush()
            self.engine = RapidOCR(config_path=config_file.name)

    def read(self, photo: Path, proposals: list) -> tuple[int, int, list[Reading]]:
        with Image.open(photo) as source:
            image = source.convert("RGB")
        return *image.size, self.read_image(image, proposals)

    def read_image(self, image: Image.Image, proposals: list) -> list[Reading]:
        readings = []
        for index, proposal in enumerate(proposals):
            bounds = crop_bounds(proposal["box"], *image.size)
            padded = crop_bounds(bounds, *image.size, padding=0.20)
            bgr = np.asarray(image.crop(padded))[:, :, ::-1].copy()
            readings.extend(self._read_crop(bgr, *padded[:2], index))
        return readings

    def _read_crop(self, bgr, left, top, proposal_index):
        original = self.engine.load_img(bgr)
        image, operations = self.engine.preprocess_img(original)
        image, operations = apply_vertical_padding(
            image, operations, self.engine.width_height_ratio, self.engine.min_height
        )
        detection = self.engine.text_det(image)
        if detection.boxes is None:
            return
        crops = self.engine.crop_text_regions(image, detection.boxes)
        classified = self.engine.text_cls(crops)
        if classified.img_list is None:
            raise RuntimeError("OCR classifier returned no images")
        recognized = self.engine.text_rec(
            TextRecInput(img=classified.img_list, return_word_box=False)
        )
        if recognized.txts is None or recognized.scores is None:
            raise RuntimeError("OCR recognizer returned no result")
        boxes = map_boxes_to_original(detection.boxes, operations, *original.shape[:2])
        for polygon, text, score in zip(boxes, recognized.txts, recognized.scores, strict=True):
            number = str(text).strip()
            if not re.fullmatch(r"[0-9]{1,16}", number) or score < 0.50:
                continue
            x, y = polygon[:, 0], polygon[:, 1]
            box = (float(x.min()) + left, float(y.min()) + top,
                   float(x.max()) + left, float(y.max()) + top)
            yield Reading(number, box, float(score), proposal_index)
