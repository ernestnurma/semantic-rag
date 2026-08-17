try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models

from config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_NAME

class QdrantManager:
    """
    Qdrant Vector Database Manager for searching corporate document embeddings.
    """
    def __init__(self, url: str = QDRANT_URL, api_key: Optional[str] = QDRANT_API_KEY, collection_name: str = QDRANT_COLLECTION_NAME):
        self.url = url
        self.api_key = api_key
        self.collection_name = collection_name
        
        if self.url in [":memory:", "memory"]:
            self.client = QdrantClient(":memory:")
        elif self.api_key:
            self.client = QdrantClient(url=self.url, api_key=self.api_key)
        else:
            self.client = QdrantClient(url=self.url)

    def search(
        self,
        query_vector: List[float],
        limit: int = 5,
        department: Optional[str] = None,
        score_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Searches Qdrant for top relevant document chunks matching query vector.
        """
        query_filter = None
        if department:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="department",
                        match=models.MatchValue(value=department)
                    )
                ]
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            query_filter=query_filter,
            score_threshold=score_threshold
        )

        matched_chunks = []
        for point in results.points:
            item = dict(point.payload or {})
            item["score"] = point.score
            matched_chunks.append(item)

        return matched_chunks
