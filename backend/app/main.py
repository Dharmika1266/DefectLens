
# ============================================================
# File: main.py
# Project: DefectLens
# Location: DefectLense/backend/app/main.py
# Purpose:
#   Initialize the FastAPI application.
#   Connect MongoDB and load the feature extractor at startup.
#   Configure CORS for frontend communication.
#   Register reference, inspection, and inspection history routes.
# ============================================================

import logging

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.database.mongodb import (
    connect_to_mongodb,
    close_mongodb_connection
)

from backend.app.routes.reference import (
    router as reference_router,
    get_embedder
)

from backend.app.routes.inspection import (
    router as inspection_router,
    history_router
)


# ============================================================
# Logging Configuration
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# Application Lifespan
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Run startup and shutdown operations.

    Startup:
        1. Connect to MongoDB.
        2. Load MobileNetV3 feature extractor.

    Shutdown:
        1. Close MongoDB connection.
    """

    logger.info("Starting DefectLens API...")

    connect_to_mongodb()

    # Load the feature extractor once at startup.
    get_embedder()

    logger.info("DefectLens API is ready.")

    yield

    close_mongodb_connection()

    logger.info("DefectLens API stopped.")


# ============================================================
# Initialize FastAPI Application
# ============================================================

app = FastAPI(
    title="DefectLens API",
    description="Visual Reference-Gallery Defect Inspector",
    version="1.0.0",
    lifespan=lifespan
)


# ============================================================
# CORS Configuration
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Register API Routers
# ============================================================

app.include_router(reference_router)
app.include_router(inspection_router)
app.include_router(history_router)


# ============================================================
# Home Endpoint
# ============================================================

@app.get("/")
def home():
    """Return basic API information."""

    return {
        "message": "Welcome to DefectLens API",
        "status": "running"
    }


# ============================================================
# Health Check Endpoint
# ============================================================

@app.get("/health")
def health():
    """Check API health."""

    return {
        "status": "healthy",
        "service": "DefectLens API"
    }
