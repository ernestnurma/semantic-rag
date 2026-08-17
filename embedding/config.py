import truststore
truststore.inject_into_ssl()

import os
from pathlib import Path
from dotenv import load_dotenv

# Base Directory for embedding project
BASE_DIR = Path(__file__).parent.resolve()
load_dotenv(BASE_DIR / ".env")

# 1. Qdrant Vector DB Server Configuration
QDRANT_URL = os.getenv("QDRANT_URL") or "http://127.0.0.1:6333"
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME") or "bank_corporate_docs"

# 2. API Keys
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")

# 3. Models & Settings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "voyage-4"
VECTOR_DIMENSION = 1024

# Document Corpus Location (checks parent dir first then local dir)
CORPUS_DIR = BASE_DIR.parent / "md-output-public" if (BASE_DIR.parent / "md-output-public").exists() else BASE_DIR / "md-output-public"

# Chunking Parameters
TARGET_CHUNK_SIZE = 1000  # Target characters per chunk
CHUNK_OVERLAP = 150       # Overlap between contiguous text chunks
