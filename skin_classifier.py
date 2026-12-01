"""Small CPU-friendly image classifier for the folder labels in dataset copy/."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import nn
from torch.nn import functional as F

IMAGE_SIZE = 112
MODEL_PATH = Path(__file__).with_name("models") / "skin_categories.pt"


class SkinCategoryNet(nn.Module):
    """Compact CNN; predicts the dataset's single folder category per image."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 24, 2),
            self._block(24, 40, 2),
            self._block(40, 64, 2),
            self._block(64, 96, 2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.25), nn.Linear(96, num_classes)
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int, stride: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(image))


def image_tensor(image: Image.Image) -> torch.Tensor:
    image = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def load_classifier(path: Path = MODEL_PATH) -> tuple[SkinCategoryNet, list[str], dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    labels = list(checkpoint["labels"])
    model = SkinCategoryNet(len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, labels, checkpoint.get("evaluation", {})


def predict_category(
    model: SkinCategoryNet, labels: list[str], image: Image.Image
) -> list[dict[str, float | str]]:
    with torch.inference_mode():
        logits = model(image_tensor(image).unsqueeze(0))
        probabilities = F.softmax(logits, dim=1)[0].cpu().numpy()
    order = np.argsort(probabilities)[::-1]
    return [
        {"category": labels[int(index)], "probability": round(float(probabilities[index]), 4)}
        for index in order
    ]
