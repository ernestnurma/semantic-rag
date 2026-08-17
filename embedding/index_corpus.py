import truststore
truststore.inject_into_ssl()

import sys
import argparse
from pathlib import Path

from config import CORPUS_DIR, TARGET_CHUNK_SIZE, CHUNK_OVERLAP
from document_chunker import CorporateDocumentChunker
from embeddings import VoyageEmbeddingClient
from qdrant_manager import QdrantManager

def main():
    parser = argparse.ArgumentParser(description="Index corporate Markdown documents into Qdrant Vector DB via Voyage AI embeddings.")
    parser.add_argument("--recreate", action="store_true", help="Force recreate Qdrant collection if it already exists.")
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR, help="Directory containing cleaned .md files.")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size for Voyage AI.")
    args = parser.parse_args()

    corpus_dir: Path = args.corpus_dir.resolve()
    if not corpus_dir.is_dir():
        print(f"Error: Corpus directory not found: {corpus_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"=== Corporate Documents RAG Indexing ===")
    print(f"Corpus Path: {corpus_dir}")

    # 1. Initialize Qdrant Collection
    qdrant = QdrantManager()
    qdrant.create_collection(force_recreate=args.recreate)

    # 2. Find and Chunk Documents
    md_files = sorted(p for p in corpus_dir.rglob("*.md"))
    print(f"Found {len(md_files)} Markdown files to process.\n")

    chunker = CorporateDocumentChunker(target_chunk_size=TARGET_CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    all_chunks = []

    for idx, md_path in enumerate(md_files, 1):
        rel_path = md_path.relative_to(corpus_dir)
        try:
            content = md_path.read_text(encoding="utf-8")
            doc_chunks = chunker.chunk_document(content, rel_path)
            all_chunks.extend(doc_chunks)
            print(f"[{idx}/{len(md_files)}] {rel_path} -> {len(doc_chunks)} chunk(s)")
        except Exception as exc:
            print(f"[{idx}/{len(md_files)}] FAILED to parse {rel_path}: {exc}", file=sys.stderr)

    total_chunks = len(all_chunks)
    print(f"\nTotal Chunks Created: {total_chunks}")
    if total_chunks == 0:
        print("No chunks created. Exiting.")
        return

    # 3. Generate Voyage AI Embeddings in Batches
    print("\nGenerating Voyage AI embeddings...")
    embedder = VoyageEmbeddingClient()
    chunk_texts = [c.text for c in all_chunks]
    
    embeddings = embedder.get_embeddings_batch(chunk_texts, batch_size=args.batch_size)
    print(f"Successfully generated {len(embeddings)} embeddings ({len(embeddings[0])} dimensions).")

    # 4. Upsert into Qdrant
    print("\nUpserting vectors and payloads into Qdrant...")
    qdrant.upsert_chunks(all_chunks, embeddings, batch_size=100)

    print("\n=== Indexing Complete! ===")
    print(f"Indexed {len(md_files)} files into Qdrant collection '{qdrant.collection_name}'.")

if __name__ == "__main__":
    main()
