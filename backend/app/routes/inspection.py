
# ============================================================
# File: inspection.py
# Project: DefectLens
# Location: DefectLense/backend/app/routes/inspection.py
# Purpose:
#   Inspect uploaded component images for visual defects.
#   Generate MobileNetV3 embeddings, compare with reference
#   images using cosine similarity, save inspection results,
#   retrieve inspection history, generate statistics,
#   and delete inspection records.
# ============================================================

import hashlib
import logging
import math
import os
import uuid

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pymongo.errors import DuplicateKeyError, PyMongoError

from backend.app.database import mongodb
from backend.app.routes.reference import get_embedder


# ============================================================
# Logger Configuration
# ============================================================

logger = logging.getLogger(__name__)


# ============================================================
# Router Configuration
# ============================================================

router = APIRouter(
    prefix="/api/v1/inspect",
    tags=["Defect Inspection"]
)

history_router = APIRouter(
    prefix="/api/v1/inspections",
    tags=["Inspection History"]
)


# ============================================================
# Configuration
# ============================================================

UPLOAD_DIR = Path("uploads/inspections")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 8 * 1024 * 1024

ALLOWED_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp"
}

# Provisional threshold based on the current dataset calibration.
# More images are required for reliable production calibration.
SIMILARITY_THRESHOLD = 0.4437


# ============================================================
# Utility Function: Cosine Similarity
# ============================================================

def calculate_cosine_similarity(embedding_a, embedding_b):
    """
    Calculate cosine similarity between two feature embeddings.

    Returns a similarity score between -1 and 1.
    """

    if len(embedding_a) != len(embedding_b):
        raise ValueError("Embedding dimensions do not match.")

    dot_product = sum(
        a * b for a, b in zip(embedding_a, embedding_b)
    )

    norm_a = math.sqrt(sum(a * a for a in embedding_a))
    norm_b = math.sqrt(sum(b * b for b in embedding_b))

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Embedding contains a zero vector.")

    similarity = dot_product / (norm_a * norm_b)

    return max(-1.0, min(1.0, similarity))


# ============================================================
# POST: Inspect Component Image
# Endpoint: POST /api/v1/inspect
# ============================================================

@router.post(
    "",
    summary="Inspect an image for visual defects"
)
async def inspect_image(
    file: UploadFile = File(...),
    component_name: str = Form(None)
):
    """
    Inspect an uploaded component image against the reference gallery.

    Steps:
        1. Validate component name and image.
        2. Generate SHA256 hash.
        3. Check duplicate inspection.
        4. Generate MobileNetV3 embedding.
        5. Retrieve reference embeddings.
        6. Calculate cosine similarity.
        7. Determine PASS or DEFECT.
        8. Save image and result in MongoDB.
        9. Return top matching references with image URLs.
    """

    # Step 1: Validate component name
    if component_name is not None:
        component_name = component_name.strip()

        if not component_name:
            raise HTTPException(
                status_code=400,
                detail="Component name cannot be empty."
            )

    # Step 2: Read and validate uploaded image
    try:
        image_bytes = await file.read(MAX_FILE_SIZE + 1)

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        if len(image_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image size must not exceed 8 MB."
            )

        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()

        with Image.open(BytesIO(image_bytes)) as image:
            image_format = image.format

            if image_format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Only JPEG, PNG and WEBP images are supported."
                )

            rgb_image = image.convert("RGB")

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file."
        )

    # Step 3: Generate SHA256 hash
    image_hash = hashlib.sha256(image_bytes).hexdigest()

    # Step 4: Check MongoDB connection
    if mongodb.reference_items is None or mongodb.inspections is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not connected."
        )

    # Step 5: Check duplicate inspection
    try:
        existing_inspection = mongodb.inspections.find_one(
            {"image_hash": image_hash},
            {"_id": 1}
        )

    except PyMongoError:
        logger.exception("Duplicate inspection check failed.")

        raise HTTPException(
            status_code=500,
            detail="Could not check duplicate inspection images."
        )

    if existing_inspection:
        raise HTTPException(
            status_code=409,
            detail="This image has already been inspected."
        )

    # Step 6: Retrieve reference images
    reference_filter = {"category": "good"}

    if component_name:
        reference_filter["component_name"] = component_name

    try:
        good_references = list(
            mongodb.reference_items.find(
                reference_filter,
                {
                    "_id": 1,
                    "component_name": 1,
                    "category": 1,
                    "filename": 1,
                    "embedding": 1
                }
            )
        )

        gallery_filter = {}

        if component_name:
            gallery_filter["component_name"] = component_name

        all_references = list(
            mongodb.reference_items.find(
                gallery_filter,
                {
                    "_id": 1,
                    "component_name": 1,
                    "category": 1,
                    "filename": 1,
                    "embedding": 1
                }
            )
        )

    except PyMongoError:
        logger.exception("Failed to retrieve reference images.")

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve reference images."
        )

    if not all_references:
        raise HTTPException(
            status_code=404,
            detail="No reference images found. Register references first."
        )

    if not good_references:
        raise HTTPException(
            status_code=400,
            detail="No good reference images available for inspection."
        )

    # Step 7: Generate MobileNetV3 embedding
    try:
        embedding = get_embedder().extract_embedding(rgb_image)

    except Exception:
        logger.exception("Embedding generation failed.")

        raise HTTPException(
            status_code=500,
            detail="Could not generate image embedding."
        )

    # Step 8: Calculate similarity and determine verdict
    try:
        scored_references = []

        for reference in all_references:
            reference_embedding = reference.get("embedding")

            if not reference_embedding:
                continue

            similarity = calculate_cosine_similarity(
                embedding,
                reference_embedding
            )

            # Include image_url so frontend can display thumbnails.
            scored_references.append({
                "reference_id": str(reference["_id"]),
                "component_name": reference.get("component_name"),
                "category": reference.get("category"),
                "filename": reference.get("filename"),
                "similarity": round(similarity, 4),
                "image_url": (
                    f"/api/v1/reference/image/{reference['_id']}"
                )
            })

        good_scores = [
            calculate_cosine_similarity(
                embedding,
                reference["embedding"]
            )
            for reference in good_references
            if reference.get("embedding")
        ]

        if not scored_references or not good_scores:
            raise ValueError("Reference embeddings are unavailable.")

        best_good_similarity = max(good_scores)

        verdict = (
            "PASS"
            if best_good_similarity >= SIMILARITY_THRESHOLD
            else "DEFECT"
        )

        # Sort references by similarity, highest first.
        scored_references.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        # Select top 3 matching references.
        top_matches = scored_references[:3]

    except (ValueError, TypeError):
        logger.exception("Similarity calculation failed.")

        raise HTTPException(
            status_code=500,
            detail="Could not compare image with reference gallery."
        )

    # Step 9: Save inspection image
    extension = ALLOWED_FORMATS[image_format]
    saved_filename = f"{uuid.uuid4().hex}{extension}"
    saved_path = UPLOAD_DIR / saved_filename

    try:
        saved_path.write_bytes(image_bytes)

    except OSError:
        logger.exception("Failed to save inspection image.")

        raise HTTPException(
            status_code=500,
            detail="Could not store inspection image."
        )

    # Step 10: Prepare MongoDB document
    created_at = datetime.now(timezone.utc)

    inspection_document = {
        "component_name": component_name,
        "filename": file.filename,
        "saved_filename": saved_filename,
        "saved_path": str(saved_path).replace("\\", "/"),
        "image_hash": image_hash,
        "embedding_dimension": len(embedding),
        "model_name": "MobileNetV3 Large",
        "verdict": verdict,
        "similarity_score": round(best_good_similarity, 4),
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "top_matches": top_matches,
        "created_at": created_at
    }

    # Step 11: Save inspection result in MongoDB
    try:
        result = mongodb.inspections.insert_one(
            inspection_document
        )

    except DuplicateKeyError:
        saved_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=409,
            detail="This image has already been inspected."
        )

    except PyMongoError:
        saved_path.unlink(missing_ok=True)

        logger.exception("Failed to save inspection result.")

        raise HTTPException(
            status_code=500,
            detail="Could not save inspection result."
        )

    # Step 12: Return inspection response
    logger.info(
        "Inspection completed: ID=%s, Verdict=%s",
        result.inserted_id,
        verdict
    )

    return {
        "message": "Image inspection completed successfully.",
        "inspection_id": str(result.inserted_id),
        "component_name": component_name,
        "filename": file.filename,
        "verdict": verdict,
        "similarity_score": round(best_good_similarity, 4),
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "model_name": "MobileNetV3 Large",
        "embedding_dimension": len(embedding),
        "top_matches": top_matches,
        "created_at": created_at.isoformat()
    }


# ============================================================
# GET: Inspection History
# Endpoint: GET /api/v1/inspections
# ============================================================

@history_router.get(
    "",
    summary="Get inspection history",
    description="Retrieve inspection records with pagination and verdict filtering."
)
async def get_inspections(
    page: int = Query(1, ge=1),
    limit: int = Query(10, ge=1, le=100),
    verdict: str = Query(None)
):
    """
    Retrieve inspection history from MongoDB.

    Supports pagination and optional PASS/DEFECT filtering.
    """

    if mongodb.inspections is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not connected."
        )

    query = {}

    # Validate verdict filter
    if verdict:
        verdict = verdict.strip().upper()

        if verdict not in ["PASS", "DEFECT"]:
            raise HTTPException(
                status_code=400,
                detail="Verdict must be PASS or DEFECT."
            )

        query["verdict"] = verdict

    try:
        total_records = mongodb.inspections.count_documents(query)

        skip = (page - 1) * limit

        records = list(
            mongodb.inspections.find(
                query,
                {
                    "image_hash": 0
                }
            )
            .sort("created_at", -1)
            .skip(skip)
            .limit(limit)
        )

        total_pages = math.ceil(total_records / limit)

        for record in records:
            record["_id"] = str(record["_id"])

            if record.get("created_at"):
                record["created_at"] = record["created_at"].isoformat()

    except PyMongoError:
        logger.exception("Failed to retrieve inspection history.")

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve inspection history."
        )

    return {
        "total_records": total_records,
        "page": page,
        "limit": limit,
        "total_pages": total_pages,
        "inspections": records
    }


# ============================================================
# GET: Inspection Statistics
# Endpoint: GET /api/v1/inspections/stats
# ============================================================

@history_router.get(
    "/stats",
    summary="Get defect inspection statistics",
    description="Get PASS and DEFECT counts using MongoDB aggregation."
)
async def get_inspection_statistics():
    """
    Generate inspection statistics using MongoDB aggregation.

    Returns total inspections, PASS count, DEFECT count,
    and their respective percentages.
    """

    if mongodb.inspections is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not connected."
        )

    pipeline = [
        {
            "$group": {
                "_id": "$verdict",
                "count": {"$sum": 1}
            }
        }
    ]

    try:
        aggregation_result = list(
            mongodb.inspections.aggregate(pipeline)
        )

        pass_count = 0
        defect_count = 0

        for item in aggregation_result:
            if item["_id"] == "PASS":
                pass_count = item["count"]

            elif item["_id"] == "DEFECT":
                defect_count = item["count"]

        total_inspections = pass_count + defect_count

        if total_inspections > 0:
            pass_percentage = round(
                (pass_count / total_inspections) * 100, 2
            )

            defect_percentage = round(
                (defect_count / total_inspections) * 100, 2
            )
        else:
            pass_percentage = 0.0
            defect_percentage = 0.0

    except PyMongoError:
        logger.exception("Failed to generate inspection statistics.")

        raise HTTPException(
            status_code=500,
            detail="Could not generate inspection statistics."
        )

    logger.info(
        "Inspection statistics generated: Total=%s, PASS=%s, DEFECT=%s",
        total_inspections,
        pass_count,
        defect_count
    )

    return {
        "total_inspections": total_inspections,
        "pass_count": pass_count,
        "defect_count": defect_count,
        "pass_percentage": pass_percentage,
        "defect_percentage": defect_percentage
    }


# ============================================================
# DELETE: Inspection
# Endpoint: DELETE /api/v1/inspections/{inspection_id}
# ============================================================

@history_router.delete(
    "/{inspection_id}",
    summary="Delete an inspection",
    description="Delete an inspection record and its associated image."
)
async def delete_inspection(inspection_id: str):
    """
    Delete an inspection record from MongoDB and its stored image.

    Args:
        inspection_id: MongoDB ObjectId of the inspection.

    Returns:
        Confirmation message and deleted inspection ID.
    """

    if mongodb.inspections is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not connected."
        )

    try:
        object_id = ObjectId(inspection_id)

    except InvalidId:
        raise HTTPException(
            status_code=400,
            detail="Invalid inspection ID."
        )

    try:
        inspection = mongodb.inspections.find_one(
            {"_id": object_id}
        )

        if inspection is None:
            raise HTTPException(
                status_code=404,
                detail="Inspection not found."
            )

        saved_path = inspection.get("saved_path")

        mongodb.inspections.delete_one(
            {"_id": object_id}
        )

        if saved_path and os.path.isfile(saved_path):
            try:
                os.remove(saved_path)

            except OSError:
                logger.exception(
                    "Inspection deleted, but image file could not be removed."
                )

        logger.info(
            "Inspection deleted successfully: %s",
            inspection_id
        )

        return {
            "message": "Inspection deleted successfully.",
            "inspection_id": inspection_id
        }

    except HTTPException:
        raise

    except PyMongoError:
        logger.exception("Failed to delete inspection.")

        raise HTTPException(
            status_code=500,
            detail="Could not delete inspection."
        )
