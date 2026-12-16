
# ============================================================
# File: embedder.py
# Project: DefectLens
# Location: DefectLense/backend/app/services/embedder.py
# Purpose:
#   Load pretrained MobileNetV3 Large model once.
#   Convert input images into normalized 960-dimensional
#   feature embeddings for visual defect inspection.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models, transforms
from PIL import Image


class FeatureEmbedder:
    """
    Loads MobileNetV3 Large and extracts image embeddings.
    The model is loaded once and reused for multiple requests.
    """

    def __init__(self):
        """Initialize the pretrained MobileNetV3 model."""

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        weights = models.MobileNet_V3_Large_Weights.DEFAULT

        self.model = models.mobilenet_v3_large(
            weights=weights
        )

        # Remove classification head to obtain feature embeddings.
        self.model.classifier = nn.Identity()

        self.model = self.model.to(self.device)
        self.model.eval()

        # Keep preprocessing consistent with model experiments.
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.feature_dimension = 960

        print(
            f"MobileNetV3 loaded successfully on {self.device}"
        )

    def extract_embedding(self, image: Image.Image) -> list:
        """
        Convert a PIL image into a normalized feature vector.

        Args:
            image: Input PIL image.

        Returns:
            A list containing 960 normalized feature values.
        """

        # Ensure image has three RGB channels.
        image = image.convert("RGB")

        # Preprocess and add batch dimension.
        image_tensor = self.transform(image).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        # Extract features without calculating gradients.
        with torch.no_grad():
            features = self.model(image_tensor)

            # L2 normalize the feature vector.
            features = F.normalize(
                features,
                p=2,
                dim=1
            )

        # Convert tensor into a Python list for MongoDB storage.
        embedding = features.squeeze(0).cpu().tolist()

        return embedding
