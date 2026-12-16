
# =====================================================
# File: test_mongodb.py
# Project: DefectLens
# Location: DefectLense/test_mongodb.py
# Purpose: Verify MongoDB connection and collections
# =====================================================

from backend.app.database.mongodb import (
    connect_to_mongodb,
    close_mongodb_connection,
    database
)

try:
    connect_to_mongodb()

    from backend.app.database import mongodb

    print("MongoDB connected successfully!")
    print("Database:", mongodb.database.name)
    print(
        "Collections:",
        mongodb.database.list_collection_names()
    )

finally:
    close_mongodb_connection()
