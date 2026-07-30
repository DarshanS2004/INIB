from __future__ import annotations

from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import CLASS_NAMES, DEVICE, MODEL_PATH
from src.model import DigitCNN


def load_model_checkpoint() -> tuple[DigitCNN | None, dict | None]:
    if not MODEL_PATH.exists():
        return None, None

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model = DigitCNN().to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def _center_digit(image: Image.Image) -> Image.Image:
    bbox = image.getbbox()
    if bbox is None:
        return image.resize((28, 28))

    cropped = image.crop(bbox)
    cropped.thumbnail((20, 20))
    canvas = Image.new("L", (28, 28))
    x_offset = (28 - cropped.width) // 2
    y_offset = (28 - cropped.height) // 2
    canvas.paste(cropped, (x_offset, y_offset))
    return canvas


def preprocess_image(image_bytes: bytes) -> tuple[Image.Image, np.ndarray]:
    image = Image.open(BytesIO(image_bytes)).convert("L")
    original = image.copy()
    image = ImageOps.autocontrast(image)

    array = np.asarray(image)
    if array.mean() > 127:
        image = ImageOps.invert(image)

    thresholded = image.point(lambda pixel: 255 if pixel > 40 else 0)
    centered = _center_digit(thresholded)
    normalized = np.asarray(centered, dtype=np.float32) / 255.0
    return original, normalized


def predict_digit(image_bytes: bytes) -> dict:
    model, checkpoint = load_model_checkpoint()
    if model is None or checkpoint is None:
        raise FileNotFoundError("No trained checkpoint is available yet.")

    _, processed = preprocess_image(image_bytes)
    tensor = torch.tensor(processed, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    predicted_index = int(np.argmax(probabilities))
    confidence_ranking = [
        {"digit": label, "confidence": float(probabilities[index])}
        for index, label in enumerate(CLASS_NAMES)
    ]
    confidence_ranking.sort(key=lambda item: item["confidence"], reverse=True)

    return {
        "prediction": str(predicted_index),
        "top_confidence": float(probabilities[predicted_index]),
        "distribution": confidence_ranking,
        "dataset_name": checkpoint["dataset_name"],
        "processed_image": processed,
    }

