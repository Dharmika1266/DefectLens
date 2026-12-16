
# =====================================================
# File: test_embedder.py
# Project: DefectLens
# Location: DefectLense/test_embedder.py
# Purpose: Test MobileNetV3 feature embedding service
# =====================================================

from PIL import Image
from backend.app.services.embedder import FeatureEmbedder

# Initialize model once
embedder = FeatureEmbedder()

# Load a sample good image
image = Image.open("dataset/good/images.jfif")

# Extract embedding
embedding = embedder.extract_embedding(image)

print("\nEmbedding generated successfully!")
print("Embedding dimensions:", len(embedding))
print("First 5 values:", embedding[:5])
print("Embedding type:", type(embedding))
