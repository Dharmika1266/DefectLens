
# =====================================================
# File: compare_embeddings.py
# Project: DefectLens
# Location: DefectLense/compare_embeddings.py
# Purpose: Compare ResNet50 and MobileNetV3 feature
#          separation using cosine similarity
# =====================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
from itertools import combinations
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load ResNet50
resnet = models.resnet50(weights="DEFAULT")
resnet.fc = nn.Identity()
resnet = resnet.to(device).eval()

# Load MobileNetV3
mobilenet = models.mobilenet_v3_large(weights="DEFAULT")
mobilenet.classifier = nn.Identity()
mobilenet = mobilenet.to(device).eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset_path = Path("dataset")
categories = ["good", "surface_crack", "missing_pin"]

embeddings = {
    "ResNet50": [],
    "MobileNetV3": []
}

labels = []

# Extract embeddings
for category in categories:
    folder = dataset_path / category

    for image_path in sorted(folder.iterdir()):
        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".jfif"
        ]:
            continue

        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            res_features = F.normalize(resnet(image), p=2, dim=1)
            mobile_features = F.normalize(mobilenet(image), p=2, dim=1)

        embeddings["ResNet50"].append(
            res_features.cpu().squeeze(0)
        )
        embeddings["MobileNetV3"].append(
            mobile_features.cpu().squeeze(0)
        )

        labels.append(category)

# Calculate pairwise cosine similarities
def calculate_similarities(feature_list):
    same_class = []
    different_class = []

    for i, j in combinations(range(len(labels)), 2):
        similarity = F.cosine_similarity(
            feature_list[i].unsqueeze(0),
            feature_list[j].unsqueeze(0)
        ).item()

        if labels[i] == labels[j]:
            same_class.append(similarity)
        else:
            different_class.append(similarity)

    return same_class, different_class


# Compare both models
for model_name, feature_list in embeddings.items():

    same, different = calculate_similarities(feature_list)

    print("\nModel:", model_name)
    print("Same category pairs:", len(same))
    print("Different category pairs:", len(different))
    print("Average same-category similarity:", round(sum(same) / len(same), 4))
    print("Average different-category similarity:", round(sum(different) / len(different), 4))

    # Plot similarity distributions
    plt.figure(figsize=(8, 5))

    plt.hist(same, bins=15, alpha=0.6, label="Same Category")
    plt.hist(different, bins=15, alpha=0.6, label="Different Categories")

    plt.xlabel("Cosine Similarity")
    plt.ylabel("Number of Image Pairs")
    plt.title(model_name + " Similarity Distribution")
    plt.legend()

    output_file = model_name.lower() + "_comparison.png"
    plt.savefig(output_file)
    plt.close()

    print("Graph saved:", output_file)

print("\nModel comparison completed!")
