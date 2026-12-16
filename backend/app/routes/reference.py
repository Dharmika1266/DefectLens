
# ============================================================
# File: reference.py
# Project: DefectLens
# Location: DefectLense/backend/app/routes/reference.py
# Purpose:
#   Register reference images for visual defect inspection.
#   Validate uploaded images, generate SHA256 hashes,
#   extract MobileNetV3 embeddings, and store metadata
#   and embeddings in MongoDB.
# ============================================================

import hashlib
import logging
import uuid

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException
)

from PIL import Image, UnidentifiedImageError
from bson import ObjectId
from fastapi.responses import FileResponse
from pymongo.errors import (
    DuplicateKeyError,
    PyMongoError
)

from backend.app.database import mongodb
from backend.app.services.embedder import FeatureEmbedder


# Logger configuration
logger = logging.getLogger(__name__)


# API router configuration
router = APIRouter(
    prefix="/api/v1/reference",
    tags=["Reference Images"]
)


# Directory for storing uploaded reference images
UPLOAD_DIR = Path("uploads/references")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# Maximum upload size: 8 MB
MAX_FILE_SIZE = 8 * 1024 * 1024


# Supported image formats
ALLOWED_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp"
}


# Allowed reference categories
ALLOWED_CATEGORIES = [
    "good",
    "surface_crack",
    "missing_pin"
]


# Shared feature extractor instance
embedder = None


def get_embedder():
    """
    Return the shared MobileNetV3 feature extractor.

    The model is initialized only once and reused
    for subsequent reference image uploads.
    """

    global embedder

    if embedder is None:
        embedder = FeatureEmbedder()

    return embedder


@router.post("")
async def register_reference(
    component_name: str = Form(...),
    category: str = Form(...),
    description: str = Form(""),
    file: UploadFile = File(...)
):
    """
    Register a reference image in the gallery.

    Steps:
        1. Validate component name and category.
        2. Validate uploaded image and file size.
        3. Generate SHA256 image hash.
        4. Check for duplicate reference images.
        5. Generate MobileNetV3 feature embedding.
        6. Save image locally.
        7. Store metadata and embedding in MongoDB.

    Returns:
        Reference ID, category, image hash and
        embedding dimension.
    """

    # --------------------------------------------------------
    # Step 1: Validate input fields
    # --------------------------------------------------------

    component_name = component_name.strip()
    category = category.strip().lower()
    description = description.strip()

    if not component_name:
        raise HTTPException(
            status_code=400,
            detail="Component name cannot be empty."
        )

    if category not in ALLOWED_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Invalid reference category.",
                "allowed_categories": ALLOWED_CATEGORIES
            }
        )

    # --------------------------------------------------------
    # Step 2: Read and validate uploaded image
    # --------------------------------------------------------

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

        # Verify image integrity.
        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()

        # Reopen image to get its actual format.
        with Image.open(BytesIO(image_bytes)) as image:
            image_format = image.format

            if image_format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Only JPEG, PNG and WEBP images are supported."
                )

            # Convert image into RGB for model processing.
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

    # --------------------------------------------------------
    # Step 3: Generate SHA256 hash
    # --------------------------------------------------------

    image_hash = hashlib.sha256(
        image_bytes
    ).hexdigest()

    # --------------------------------------------------------
    # Step 4: Check MongoDB connection
    # --------------------------------------------------------

    if mongodb.reference_items is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not connected."
        )

    # --------------------------------------------------------
    # Step 5: Check for duplicate image
    # --------------------------------------------------------

    try:
        existing_reference = mongodb.reference_items.find_one(
            {"image_hash": image_hash},
            {"_id": 1}
        )

    except PyMongoError:
        logger.exception("MongoDB duplicate check failed.")

        raise HTTPException(
            status_code=500,
            detail="Could not check existing reference images."
        )

    if existing_reference:
        raise HTTPException(
            status_code=409,
            detail="This reference image already exists."
        )

    # --------------------------------------------------------
    # Step 6: Generate image embedding
    # --------------------------------------------------------

    try:
        embedding = get_embedder().extract_embedding(
            rgb_image
        )

    except Exception:
        logger.exception("Feature embedding generation failed.")

        raise HTTPException(
            status_code=500,
            detail="Could not generate image embedding."
        )

    # --------------------------------------------------------
    # Step 7: Generate unique image filename
    # --------------------------------------------------------

    extension = ALLOWED_FORMATS[image_format]

    saved_filename = f"{uuid.uuid4().hex}{extension}"

    saved_path = UPLOAD_DIR / saved_filename

    # --------------------------------------------------------
    # Step 8: Prepare MongoDB document
    # --------------------------------------------------------

    document = {
        "component_name": component_name,
        "category": category,
        "description": description,

        "filename": file.filename,
        "saved_filename": saved_filename,
        "saved_path": str(saved_path).replace("\\", "/"),

        "image_hash": image_hash,

        "embedding": embedding,
        "embedding_dimension": len(embedding),
        "model_name": "MobileNetV3 Large",

        "created_at": datetime.now(timezone.utc)
    }

    # --------------------------------------------------------
    # Step 9: Save image and insert MongoDB document
    # --------------------------------------------------------

    try:
        # Save uploaded image to local storage.
        saved_path.write_bytes(image_bytes)

        # Insert reference metadata and embedding.
        result = mongodb.reference_items.insert_one(
            document
        )

    except DuplicateKeyError:
        # Remove local image if duplicate index rejects it.
        saved_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=409,
            detail="This reference image already exists."
        )

    except PyMongoError:
        # Remove local image if database insertion fails.
        saved_path.unlink(missing_ok=True)

        logger.exception(
            "Failed to insert reference image into MongoDB."
        )

        raise HTTPException(
            status_code=500,
            detail="Could not save reference image in database."
        )

    except OSError:
        logger.exception(
            "Failed to save reference image locally."
        )

        raise HTTPException(
            status_code=500,
            detail="Could not store uploaded image."
        )

    # --------------------------------------------------------
    # Step 10: Return successful response
    # --------------------------------------------------------

    logger.info(
        "Reference image registered successfully: %s",
        result.inserted_id
    )

    return {
        "message": "Reference image registered successfully.",

        "reference_id": str(result.inserted_id),

        "component_name": component_name,
        "category": category,

        "filename": file.filename,

        "embedding_dimension": len(embedding),
        "model_name": "MobileNetV3 Large",

        "image_hash": image_hash,

        "created_at": document["created_at"].isoformat()
    }


# ============================================================
# File: reference.py
# Project: DefectLens
# Location: DefectLense/backend/app/routes/reference.py
# Purpose:
#   Retrieve reference gallery metadata and serve stored
#   reference images to the frontend dashboard.
# ============================================================

@router.get("", summary="Get all reference images")
async def get_all_references():
    """
    Retrieve all registered reference images from MongoDB.
    Embeddings are excluded from the response.
    An image URL is included for frontend display.
    """
    try:
        references = list(
            mongodb.reference_items.find(
                {},
                {"embedding": 0}
            ).sort("created_at", -1)
        )

        for reference in references:
            reference_id = str(reference["_id"])

            reference["_id"] = reference_id

            # Provide a browser-accessible image URL.
            reference["image_url"] = (
                f"/api/v1/reference/image/{reference_id}"
            )

            # Convert MongoDB datetime into JSON-safe format.
            if reference.get("created_at"):
                reference["created_at"] = (
                    reference["created_at"].isoformat()
                )

        return {
            "total": len(references),
            "references": references
        }

    except Exception:
        logger.exception("Failed to retrieve reference images.")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve reference images."
        )


# ============================================================
# Serve Reference Image
# ============================================================

@router.get(
    "/image/{reference_id}",
    summary="Get reference image"
)
async def get_reference_image(reference_id: str):
    """
    Serve a stored reference image using its MongoDB ID.
    """

    if not ObjectId.is_valid(reference_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid reference ID."
        )

    try:
        reference = mongodb.reference_items.find_one(
            {"_id": ObjectId(reference_id)},
            {"saved_path": 1}
        )

        if not reference:
            raise HTTPException(
                status_code=404,
                detail="Reference image not found."
            )

        image_path = Path(reference.get("saved_path", ""))

        if not image_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Reference image file not found."
            )

        return FileResponse(
            path=image_path,
            media_type="image/jpeg" if image_path.suffix.lower() in
            [".jpg", ".jpeg"] else
            "image/png" if image_path.suffix.lower() == ".png" else
            "image/webp",
            filename=image_path.name
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Failed to serve reference image.")

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve reference image."
        )
