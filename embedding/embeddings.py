import truststore
truststore.inject_into_ssl()

import sys
import time
import requests
from pathlib import Path
from typing import List

from config import VOYAGE_API_KEY, EMBEDDING_MODEL

class VoyageEmbeddingClient:
    """
    Voyage AI Embedding Client supporting single and batch vector generation.
    """
    def __init__(self, api_key: str = VOYAGE_API_KEY, model: str = EMBEDDING_MODEL):
        if not api_key:
            raise ValueError("VOYAGE_API_KEY is not set in environment or config.py")
        self.api_key = api_key
        self.model = model
        self.url = "https://api.voyageai.com/v1/embeddings"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def get_embedding(self, text: str) -> List[float]:
        res = self.get_embeddings_batch([text])
        return res[0]

    def get_embeddings_batch(self, texts: List[str], batch_size: int = 64, max_retries: int = 3) -> List[List[float]]:
        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            payload = {
                "model": self.model,
                "input": batch
            }

            for attempt in range(1, max_retries + 1):
                try:
                    resp = requests.post(self.url, json=payload, headers=self.headers, timeout=60)
                    if resp.status_code == 200:
                        data = resp.json()
                        # Sort by index to maintain original order
                        items = sorted(data["data"], key=lambda x: x["index"])
                        all_embeddings.extend([item["embedding"] for item in items])
                        break
                    elif resp.status_code == 429:
                        time.sleep(2 * attempt)
                    else:
                        resp.raise_for_status()
                except Exception as exc:
                    if attempt == max_retries:
                        raise RuntimeError(f"Voyage AI embedding failed after {max_retries} attempts: {exc}")
                    time.sleep(1.5 * attempt)

        return all_embeddings
