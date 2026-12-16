
# =====================================================
# File: calibrate_threshold.py
# Project: DefectLens
# Location: DefectLense/calibrate_threshold.py
# Purpose: Calibrate PASS/DEFECT similarity threshold
#          using good reference images
# =====================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load models
resnet = models.resnet50(weights="DEFAULT")
resnet.fc = nn.Identity()
resnet = resnet.to(device).eval()

mobilenet = models.mobilenet_v3_large(weights="DEFAULT")
mobilenet.classifier = nn.Identity()
mobilenet = mobilenet.to(device).eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

categories = ["good", "surface_crack", "missing_pin"]

# Store image features
features = {
    "ResNet50": {"good": [], "defect": []},
    "MobileNetV3": {"good": [], "defect": []}
}

for category in categories:
    folder = Path("dataset") / category

    for image_path in sorted(folder.iterdir()):
        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".jfif"
        ]:
            continue

        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            res = F.normalize(resnet(image), p=2, dim=1)
            mob = F.normalize(mobilenet(image), p=2, dim=1)

        label = "good" if category == "good" else "defect"

        features["ResNet50"][label].append(res.cpu().squeeze(0))
        features["MobileNetV3"][label].append(mob.cpu().squeeze(0))


def get_scores(model_features):
    good_images = model_features["good"]
    defect_images = model_features["defect"]

    good_scores = []
    defect_scores = []

    # Each good image is compared with OTHER good images.
    for i, image in enumerate(good_images):
        references = good_images[:i] + good_images[i + 1:]

        similarities = [
            F.cosine_similarity(
                image.unsqueeze(0),
                ref.unsqueeze(0)
            ).item()
            for ref in references
        ]

        good_scores.append(max(similarities))

    # Each defect image is compared with all good references.
    for image in defect_images:
        similarities = [
            F.cosine_similarity(
                image.unsqueeze(0),
                ref.unsqueeze(0)
            ).item()
            for ref in good_images
        ]

        defect_scores.append(max(similarities))

    return good_scores, defect_scores


for model_name, model_features in features.items():

    good_scores, defect_scores = get_scores(model_features)

    candidates = sorted(set(
        good_scores + defect_scores
    ))

    # Test thresholds between observed scores.
    thresholds = [
        (candidates[i] + candidates[i + 1]) / 2
        for i in range(len(candidates) - 1)
    ]

    results = []

    for threshold in thresholds:
        false_positives = sum(
            score < threshold for score in good_scores
        )

        false_negatives = sum(
            score >= threshold for score in defect_scores
        )

        results.append((
            false_positives + false_negatives,
            false_positives,
            false_negatives,
            threshold
        ))

    best = min(results)

    total_good = len(good_scores)
    total_defect = len(defect_scores)

    print("\nModel:", model_name)
    print("Good images:", total_good)
    print("Defect images:", total_defect)
    print("Best threshold:", round(best[3], 4))
    print("False positives:", best[1], "/", total_good)
    print("False negatives:", best[2], "/", total_defect)
    print("Total errors:", best[0])
    print("Good image scores:", [round(x, 4) for x in good_scores])
    print("Defect image scores:", [round(x, 4) for x in defect_scores])

print("\nThreshold calibration completed!")
