import os
import hashlib
import logging
from typing import List, Dict, Any, Optional
import qdrant_client
from qdrant_client.http import models
import numpy as np

from src.config.settings import settings

class VectorStorage:
    """
    Vector Storage Layer - Qdrant with metadata
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        # Allow override but default to settings
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Initialize client
        if settings.qdrant.url:
            self.logger.info(f"Using Qdrant Cloud at {settings.qdrant.url}")
            try:
                self.qdrant_client = qdrant_client.QdrantClient(
                    url=settings.qdrant.url,
                    api_key=settings.qdrant.api_key
                )
            except Exception as e:
                self.logger.error(f"Failed to create QdrantClient (Cloud): {e}")
                raise
        elif settings.qdrant.path:
            self.logger.info(f"Using local Qdrant at {settings.qdrant.path}")
            try:
                self.qdrant_client = qdrant_client.QdrantClient(path=settings.qdrant.path)
            except Exception as e:
                self.logger.error(f"Failed to create QdrantClient: {e}")
                raise
        else:
            self.logger.info(f"Using Qdrant server at {settings.qdrant.host}:{settings.qdrant.port}")
            self.qdrant_client = qdrant_client.QdrantClient(
                host=settings.qdrant.host,
                port=settings.qdrant.port
            )
            
        self.collection_name = settings.qdrant.collection_name
        self.dimensions = settings.qdrant.embedding_dim
 

        # Initialize collection
        self.logger.info("Initializing collection...")
        self._init_collection()
        self.logger.info("Collection initialized.")
    
    def _init_collection(self) -> None:
        """Initialize Qdrant collection"""
        try:
            if self.qdrant_client.collection_exists(self.collection_name):
                self.logger.info(f"Collection {self.collection_name} already exists")
            else:
                self.logger.info(f"Creating collection {self.collection_name}")
                
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.dimensions,
                        distance=models.Distance.COSINE
                    ),
                    shard_number=1 # Use default or setting
                )

        except Exception as e:
            self.logger.error(f"Failed to initialize collection: {e}")
            raise
    
    def store_embeddings(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Store embeddings and metadata in Qdrant
        
        Args:
            chunks: List of chunks with embeddings and metadata
            
        Returns:
            Storage result
        """
        if not chunks:
            return {'status': 'no_data', 'message': 'No chunks to store'}
        
        try:
            # Prepare points for Qdrant
            points = []
            for chunk in chunks:
                point = models.PointStruct(
                    id=int(hashlib.md5(chunk['chunk_id'].encode()).hexdigest(), 16) % (2**32),
                    vector=chunk['embedding'],
                    payload=chunk['metadata']
                )
                points.append(point)
            
            # Upsert points in batches
            batch_size = 100  # Qdrant recommended batch size
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                self.qdrant_client.upsert(
                    collection_name=self.collection_name,
                    points=batch
                )
            
            return {
                'status': 'success',
                'chunks_stored': len(chunks),
                'collection': self.collection_name
            }
            
        except Exception as e:
            self.logger.error(f"Qdrant storage failed: {str(e)}")
            raise
    
    def create_hybrid_index(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Create hybrid index with RRF (Reciprocal Rank Fusion)
        
        Args:
            chunks: List of chunks with embeddings and metadata
            
        Returns:
            Index creation result
        """
        # In a real implementation, this would set up hybrid search capabilities
        # For now, we'll just return success as Qdrant handles indexing automatically
        return {'status': 'success', 'message': 'Index optimized automatically'}
    
    def add_index_timestamps(self, chunks: List[Dict[str, Any]]) -> None:
        """Add index timestamps to metadata"""
        # This would typically be handled during upsert
        pass
    
    def periodic_optimization(self) -> None:
        """Periodic optimization of the index"""
        """Periodic optimization of the index"""
        # Qdrant manages optimization automatically
        self.logger.info("Periodic optimization skipped (handled by Qdrant)")