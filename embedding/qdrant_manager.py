import truststore
truststore.inject_into_ssl()

import sys
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct, PayloadSchemaType

from config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_NAME, VECTOR_DIMENSION
from document_chunker import DocumentChunk

class QdrantManager:
    """
    Qdrant Vector Database Manager for storing and retrieving corporate document embeddings.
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

    def create_collection(self, force_recreate: bool = False) -> None:
        """
        Creates or recreates the Qdrant vector collection with payload indexes.
        """
        exists = self.client.collection_exists(self.collection_name)
        if exists:
            if force_recreate:
                print(f"Recreating existing Qdrant collection: {self.collection_name}")
                self.client.delete_collection(self.collection_name)
            else:
                print(f"Collection '{self.collection_name}' already exists.")
                return

        print(f"Creating Qdrant collection '{self.collection_name}' (vector dimension: {VECTOR_DIMENSION}, Cosine)...")
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=VECTOR_DIMENSION, distance=Distance.COSINE)
        )

        # Create payload indexes for filtering by department, doc_type, or file_path
        if self.url not in [":memory:", "memory"]:
            payload_fields = ["department", "doc_type", "file_path", "doc_title"]
            for field in payload_fields:
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field,
                        field_schema=PayloadSchemaType.KEYWORD
                    )
                except Exception:
                    pass
        print(f"Collection '{self.collection_name}' created successfully with payload indexes.")

    def upsert_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]], batch_size: int = 100) -> None:
        """
        Upserts document chunks and their vectors into Qdrant in batches.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings")

        points = []
        for chunk, vec in zip(chunks, embeddings):
            # Generate deterministic UUID based on chunk_id
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            payload = chunk.to_dict()
            points.append(PointStruct(id=point_id, vector=vec, payload=payload))

        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
            print(f"Upserted points {i+1} to {min(i+batch_size, len(points))} of {len(points)}")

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
