
# =====================================================
# File: test_models.py
# Project: DefectLens
# Location: DefectLens/test_models.py
# Purpose: Load ResNet50 and MobileNetV3 models
# =====================================================

import torch
from torchvision import models
from torch import nn

# Check CPU or GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Load ResNet50
print("\nLoading ResNet50...")

resnet50 = models.resnet50(weights="DEFAULT")
resnet50.fc = nn.Identity()
resnet50 = resnet50.to(device)
resnet50.eval()

print("ResNet50 loaded successfully!")

# Load MobileNetV3
print("\nLoading MobileNetV3...")

mobilenet = models.mobilenet_v3_large(weights="DEFAULT")
mobilenet.classifier = nn.Identity()
mobilenet = mobilenet.to(device)
mobilenet.eval()

print("MobileNetV3 loaded successfully!")

print("\nBoth models are ready!")
