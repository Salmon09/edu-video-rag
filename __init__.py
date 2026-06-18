"""
Edu-VideoRAG Backend Package Initialization.

This file marks the 'backend' folder as a structured Python package. It exposes
the core multimodal ingestion and spatiotemporal vector retrieval interfaces 
for clean import boundaries in our main server script.
"""

from .ingestion import run_ingestion_pipeline
from .retrieval import query_vector_database

# Explicitly define exposed package boundaries
__all__ = [
    "run_ingestion_pipeline",
    "query_vector_database"
]