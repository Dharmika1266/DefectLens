
# =====================================================
# File: extract_features.py
# Project: DefectLens
# Location: DefectLens/extract_features.py
# Purpose: Extract image features using ResNet50
#          and MobileNetV3
# =====================================================

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import torch.nn.functional as F

# Select device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load ResNet50
resnet = models.resnet50(weights="DEFAULT")
resnet.fc = nn.Identity()
resnet = resnet.to(device)
resnet.eval()

# Load MobileNetV3
mobilenet = models.mobilenet_v3_large(weights="DEFAULT")
mobilenet.classifier = nn.Identity()
mobilenet = mobilenet.to(device)
mobilenet.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Dataset folder
dataset_path = Path("dataset")

categories = ["good", "surface_crack", "missing_pin"]

# Extract features from images
for category in categories:

    folder = dataset_path / category

    for image_path in folder.iterdir():

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".jfif"
        ]:
            continue

        image = Image.open(image_path).convert("RGB")

        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():

            resnet_features = resnet(image)
            mobilenet_features = mobilenet(image)

            # L2 Normalization
            resnet_features = F.normalize(resnet_features, p=2, dim=1)
            mobilenet_features = F.normalize(mobilenet_features, p=2, dim=1)

        print("\nImage:", image_path.name)
        print("Category:", category)
        print("ResNet50 Embedding:", resnet_features.shape)
        print("MobileNetV3 Embedding:", mobilenet_features.shape)

print("\nFeature extraction completed!")
