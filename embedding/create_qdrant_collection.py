import truststore
truststore.inject_into_ssl()

import sys
import argparse
from pathlib import Path

from qdrant_manager import QdrantManager
from config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_NAME, VECTOR_DIMENSION

def main():
    parser = argparse.ArgumentParser(description="Create or reset Qdrant collection for Corporate RAG.")
    parser.add_argument("--url", type=str, default=QDRANT_URL, help=f"Qdrant server URL (default from config: {QDRANT_URL})")
    parser.add_argument("--collection", type=str, default=QDRANT_COLLECTION_NAME, help=f"Collection name (default from config: {QDRANT_COLLECTION_NAME})")
    parser.add_argument("--recreate", action="store_true", help="Force recreate collection if it already exists.")
    args = parser.parse_args()

    print(f"=== Qdrant Collection Setup ===")
    print(f"Server URL    : {args.url}")
    print(f"Collection    : {args.collection}")
    print(f"Vector Dim    : {VECTOR_DIMENSION} (Cosine distance)")
    if QDRANT_API_KEY:
        print(f"API Key       : Configured")
    print(f"===============================")

    try:
        qdrant = QdrantManager(url=args.url, api_key=QDRANT_API_KEY, collection_name=args.collection)
        qdrant.create_collection(force_recreate=args.recreate)
        print("\n✅ Qdrant Collection setup complete!")
    except Exception as exc:
        print(f"\n❌ Error setting up Qdrant collection: {exc}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
