"""Convert pixel OCR readings to the project’s Label Studio configuration."""


def prediction(width, height, readings, *, model_version):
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
    return dict(model_version=model_version, result=result)
