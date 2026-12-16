
# ============================================================
# File: mongodb.py
# Project: DefectLens
# Location: DefectLense/backend/app/database/mongodb.py
# Purpose:
#   Connect FastAPI application to MongoDB.
#   Provide database collections and create indexes.
# ============================================================

import os
import logging

from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import PyMongoError

logger = logging.getLogger(__name__)

# MongoDB connection URL
MONGODB_URL = os.getenv(
    "MONGODB_URL",
    "mongodb://localhost:27017/"
)

DATABASE_NAME = "defectlens"

client = None
database = None

reference_items = None
inspections = None


def connect_to_mongodb():
    """
    Connect to MongoDB and initialize collections.
    Create indexes required by DefectLens.
    """

    global client, database
    global reference_items, inspections

    try:
        client = MongoClient(
            MONGODB_URL,
            serverSelectionTimeoutMS=5000
        )

        # Verify MongoDB connection.
        client.admin.command("ping")

        database = client[DATABASE_NAME]

        reference_items = database["reference_items"]
        inspections = database["inspections"]

        # Unique image hash prevents duplicate references.
        reference_items.create_index(
            [("image_hash", ASCENDING)],
            unique=True
        )

        # Unique hash also supports duplicate inspection checks.
        inspections.create_index(
            [("image_hash", ASCENDING)],
            unique=True
        )

        # Useful indexes for filtering and pagination.
        inspections.create_index(
            [("verdict", ASCENDING)]
        )

        inspections.create_index(
            [("created_at", DESCENDING)]
        )

        logger.info("MongoDB connected successfully.")

    except PyMongoError:
        logger.exception("MongoDB connection failed.")
        raise


def close_mongodb_connection():
    """Close MongoDB connection when application shuts down."""

    global client

    if client is not None:
        client.close()
        logger.info("MongoDB connection closed.")
