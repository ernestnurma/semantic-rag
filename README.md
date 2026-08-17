# Semantic RAG — Corporate Document Q&A

A Retrieval-Augmented Generation (RAG) system for corporate document question answering. It ingests Markdown documents, builds a vector index using **Voyage AI** embeddings and **Qdrant**, and serves answers through a **Telegram Bot** powered by **DeepSeek LLM**.

---

## Architecture

```
semantic-rag/
├── embedding/                  ← Document ingestion & vector indexing pipeline
│   ├── config.py               ← Environment config (Qdrant, Voyage AI, chunking)
│   ├── document_chunker.py     ← Semantic Markdown chunker (headings, tables, overlap)
│   ├── embeddings.py           ← Voyage AI embedding client (batch, retry, backoff)
│   ├── qdrant_manager.py       ← Qdrant collection management & upsert
│   ├── create_qdrant_collection.py  ← One-off collection creation script
│   ├── index_corpus.py         ← Full ETL pipeline: scan → chunk → embed → upsert
│   └── pyproject.toml
│
├── telegram_bot/               ← Telegram interface & RAG inference
│   ├── config.py               ← Environment config (Qdrant, Voyage, DeepSeek, Telegram)
│   ├── bot.py                  ← Async multi-user Telegram bot
│   ├── rag_engine.py           ← RAG orchestration (search, context, LLM, clarifications)
│   ├── embeddings.py           ← Voyage AI query embedding client
│   ├── qdrant_manager.py       ← Qdrant search client
│   ├── tests/                  ← Unit tests (test_bot.py, test_rag.py)
│   └── pyproject.toml
│
└── md-output-public/           ← Markdown document corpus (by department)
```

---

## How It Works

1. **Chunking** — Markdown documents are split into semantic chunks respecting heading hierarchy, tables, and paragraph boundaries. Each chunk carries metadata (department, document type, title, section breadcrumb).

2. **Embedding** — Chunks are converted to 1024-dimensional vectors via Voyage AI (`voyage-4` model) with batched requests and automatic retry.

3. **Indexing** — Vectors and metadata are upserted into a Qdrant collection with cosine similarity and payload indices.

4. **Retrieval & Generation** — The Telegram bot embeds user queries, retrieves top-K chunks from Qdrant, constructs a context prompt, and generates answers with DeepSeek LLM. Provides concise answers by default, comprehensive answers on request, and interactive clarifications for ambiguous queries.

---

## Models & Algorithms

| Component | Technology | Details |
|-----------|-----------|---------|
| **Embedding** | [Voyage AI](https://www.voyageai.com/) — `voyage-4` | 1024-dimensional dense vectors; batched requests (batch size 64) with automatic retry and exponential backoff on rate limits (HTTP 429) |
| **Vector Search** | [Qdrant](https://qdrant.tech/) — Cosine Similarity | HNSW-indexed approximate nearest neighbor search; payload keyword indices on `department`, `doc_type`, `file_path`, `doc_title` for filtered retrieval; deterministic UUID point IDs for idempotent upserts |
| **LLM (Generation)** | [DeepSeek](https://www.deepseek.com/) — `deepseek-chat` | Accessed via OpenAI-compatible API; temperature 0.1–0.2 depending on task (clarification vs. answer); context window filled with top-K retrieved chunks formatted as structured source blocks |
| **Chunking** | Custom semantic Markdown chunker | Splits by heading hierarchy (H1–H6 as section boundaries), preserves tables as atomic units, paragraph-level splitting with configurable overlap (default 150 chars); each chunk tagged with breadcrumb path, department, and document metadata |

---

## Prerequisites

- **Python** ≥ 3.10
- [**uv**](https://github.com/astral-sh/uv) — dependency manager (recommended), or `pip`
- **Qdrant** — running instance (local Docker or remote)
- **API Keys**: Voyage AI, DeepSeek, Telegram Bot Token

### Start Qdrant locally

```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

---

## Data Requirements

> [!IMPORTANT]
> **The data fed into this application must be cleaned and ready to use for RAG.**

The ingestion pipeline assumes input Markdown files are **pre-processed and production-ready**. It does **not** perform any data cleaning, normalization, or deduplication. Before indexing, ensure your documents meet the following criteria:

- **Clean Markdown formatting** — well-structured headings (H1–H6), properly formatted tables, and no broken/malformed syntax.
- **No duplicate content** — redundant or repeated documents should be removed before ingestion to avoid polluting retrieval results.
- **Accurate and up-to-date** — outdated, draft, or irrelevant documents will degrade answer quality since the LLM treats all retrieved content as authoritative.
- **Consistent directory structure** — files should be organized by `Department/DocumentType/` so that metadata (department, doc type) is correctly extracted from file paths.
- **UTF-8 encoding** — all files must be valid UTF-8 text.
- **No binary or non-text content** — images, PDFs, and other binary assets are not supported; convert them to Markdown first.

Poor data quality will directly impact retrieval relevance and generated answer accuracy. Invest time in data preparation before running the indexing pipeline.

---

## Quick Start

### 1. Configure environment

Create `.env` files in both `embedding/` and `telegram_bot/`:

**`embedding/.env`**
```env
VOYAGE_API_KEY=your_voyage_api_key
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION_NAME=bank_corporate_docs
```

**`telegram_bot/.env`**
```env
VOYAGE_API_KEY=your_voyage_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION_NAME=bank_corporate_docs
```

### 2. Index the document corpus

```bash
cd embedding
uv sync
uv run python create_qdrant_collection.py
uv run python index_corpus.py
```

| Flag | Description | Default |
|------|-------------|---------|
| `--corpus-dir` | Path to Markdown files directory | `md-output-public` |
| `--batch-size` | Voyage AI embedding batch size | `64` |
| `--recreate` | Drop and recreate Qdrant collection before indexing | off |

### 3. Launch the Telegram Bot

```bash
cd telegram_bot
uv sync
uv run python bot.py
```

---

## Bot Commands

| Command | Description |
|---------|-------------|
| `/start` | Welcome greeting and bot capabilities |
| `/help` | Query guide and usage instructions |
| `/clear` | Reset conversation history and clarification state |
| `/status` | Qdrant connection status, vector count, and model info |

---

## Response Behavior

The bot does not have selectable modes. Instead, it adapts automatically:

- **Concise (default)** — Short, practical answers as if explaining to a colleague. Triggered for all regular queries.
- **Comprehensive** — Detailed, structured answers with full context and source citations. Triggered when the user includes keywords like *«подробно»*, *«детально»*, *«detailed»*, etc. in their query.
- **Interactive clarification** — When a query is broad or the retrieved documents contain multiple categories/options, the bot asks 1–3 clarifying questions before answering.

---

## Configuration Reference

| Variable | Used By | Description |
|----------|---------|-------------|
| `QDRANT_URL` | both | Qdrant server address |
| `QDRANT_API_KEY` | both | Qdrant auth key (optional) |
| `QDRANT_COLLECTION_NAME` | both | Collection name in Qdrant |
| `VOYAGE_API_KEY` | both | Voyage AI API key |
| `EMBEDDING_MODEL` | both | Embedding model (`voyage-4`) |
| `DEEPSEEK_API_KEY` | bot | DeepSeek LLM API key |
| `DEEPSEEK_BASE_URL` | bot | DeepSeek API endpoint |
| `DEEPSEEK_MODEL` | bot | LLM model name (`deepseek-chat`) |
| `TELEGRAM_BOT_TOKEN` | bot | Telegram bot token |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `truststore` | System SSL certificate store |
| `python-dotenv` | Load `.env` variables |
| `requests` | HTTP client for Voyage AI |
| `qdrant-client` | Qdrant Python SDK |
| `openai` | DeepSeek LLM client (OpenAI-compatible) |
| `python-telegram-bot` | Telegram Bot API |

---

## Running Tests

```bash
cd telegram_bot
uv run python -m unittest discover -s tests
```

---

## Usage in Code

```python
from embedding.document_chunker import CorporateDocumentChunker
from embedding.embeddings import VoyageEmbeddingClient
from embedding.qdrant_manager import QdrantManager
from pathlib import Path

# Chunk a document
chunker = CorporateDocumentChunker(target_chunk_size=1000, overlap=150)
content = Path("path/to/file.md").read_text(encoding="utf-8")
chunks = chunker.chunk_document(content, Path("Department/Type/Document.md"))

# Generate embeddings
embedder = VoyageEmbeddingClient()
vectors = embedder.get_embeddings_batch([c.text for c in chunks], batch_size=64)

# Index into Qdrant
qdrant = QdrantManager()
qdrant.create_collection()
qdrant.upsert_chunks(chunks, vectors)

# Search
query_vec = embedder.get_embedding("How to request time off?")
results = qdrant.search(query_vec, limit=5, department="HR")
```

---

## License

Internal use only.
