from __future__ import annotations

from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.inference import preprocess_image
from src.model import DigitCNN


def test_model_output_shape() -> None:
    model = DigitCNN()
    batch = torch.randn(4, 1, 28, 28)
    output = model(batch)
    assert tuple(output.shape) == (4, 10)


def test_preprocess_image_returns_28_by_28_values() -> None:
    canvas = Image.new("L", (100, 100), color=255)
    drawer = ImageDraw.Draw(canvas)
    drawer.line((50, 15, 50, 85), fill=0, width=10)

    buffer = BytesIO()
    canvas.save(buffer, format="PNG")
    _, processed = preprocess_image(buffer.getvalue())

    assert processed.shape == (28, 28)
    assert np.min(processed) >= 0.0
    assert np.max(processed) <= 1.0
