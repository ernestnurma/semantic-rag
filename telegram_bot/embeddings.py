try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import requests
from typing import List
from config import VOYAGE_API_KEY, EMBEDDING_MODEL

class VoyageEmbeddingClient:
    """
    Voyage AI Embedding Client for query vector generation.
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
        payload = {
            "input": [text],
            "model": self.model
        }
        resp = requests.post(self.url, json=payload, headers=self.headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["data"][0]["embedding"]
