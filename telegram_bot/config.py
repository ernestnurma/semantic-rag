try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import os
from pathlib import Path
from dotenv import load_dotenv

# Base Directory for telegram bot project
BASE_DIR = Path(__file__).parent.resolve()
load_dotenv(BASE_DIR / ".env")

# 1. Qdrant Vector DB Server Configuration
QDRANT_URL = os.getenv("QDRANT_URL") or "http://10.120.139.10:6333"
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME") or "bank_corporate_docs"

# 2. API Keys
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

# 3. Models & Settings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "voyage-4"
VECTOR_DIMENSION = 1024

DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"
