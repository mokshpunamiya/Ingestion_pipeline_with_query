import os
import json
import logging
import time
import asyncio
import hashlib
import pickle
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
from openai import AsyncOpenAI, AsyncAzureOpenAI
import numpy as np
from datetime import datetime

from src.config.settings import settings

class EmbeddingGenerator:
    """
    Embedding Generation Layer - OpenAI text-embedding-3-large with caching
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        # Default config from settings
        self.batch_size = 256
        self.cache_dir = settings.app.embedding_cache_dir
        self.cost_monitor_enabled = True
        
        self.logger = logging.getLogger(__name__)
        self.cost_monitor = CostMonitor() if self.cost_monitor_enabled else None
        
        self.max_retries = 3
        self.retry_backoff = 2
        self.normalize_vectors = True
        
        # Initialize OpenAI Client
        if settings.azure.api_key:
            self.binding = "azure_openai"
            self.client = AsyncAzureOpenAI(
                api_key=settings.azure.api_key,
                api_version=settings.azure.api_version,
                azure_endpoint=settings.azure.endpoint
            )
            self.model_name = settings.azure.embedding_deployment
        else:
            # Fallback or standard OpenAI if configured (though settings struct focuses on Azure currently)
            self.binding = "openai"
            self.client = AsyncOpenAI() # relies on OPENAI_API_KEY env var if not passed
            self.model_name = "text-embedding-3-small"
        
        # Initialize cache
        self.cache = EmbeddingCache(self.cache_dir)
        
        # Model dimensions
        self.dimensions = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536
        }.get(self.model_name, 1536)
    
    async def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for chunks with caching
        
        Args:
            chunks: List of chunks with text and metadata
            
        Returns:
            List of chunks with embeddings
        """
        if not chunks:
            return []
        
        # Extract texts and track original indices
        texts = [chunk['text'] for chunk in chunks]
        original_indices = list(range(len(chunks)))
        
        # Generate embeddings in batches
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_embeddings = await self._generate_batch_embeddings(batch_texts)
            all_embeddings.extend(batch_embeddings)
        
        # Combine with original data
        processed_chunks = []
        for i, chunk in enumerate(chunks):
            processed_chunk = chunk.copy()
            processed_chunk['embedding'] = all_embeddings[i]
            
            # Normalize vector if configured
            if self.normalize_vectors:
                processed_chunk['embedding'] = self._normalize_vector(processed_chunk['embedding'])
            
            processed_chunks.append(processed_chunk)
        
        return processed_chunks
    
    async def _generate_batch_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts"""
        if not texts:
            return []
        
        # Check cache first
        cached_embeddings = []
        uncached_texts = []
        uncached_indices = []
        
        for i, text in enumerate(texts):
            cache_key = self._generate_cache_key(text)
            cached_embedding = self.cache.get(cache_key)
            
            if cached_embedding is not None:
                cached_embeddings.append(cached_embedding)
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # Generate embeddings for uncached texts
        new_embeddings = []
        if uncached_texts:
            try:
                # Batch processing with retry logic
                for attempt in range(self.max_retries):
                    try:
                        response = await self._call_openai_embeddings(uncached_texts)
                        break
                    except Exception as e:
                        if attempt == self.max_retries - 1:
                            raise
                        self.logger.warning(f"Retry {attempt + 1} for embeddings: {str(e)}")
                        await asyncio.sleep(self.retry_backoff ** attempt)
                
                # Extract embeddings
                new_embeddings = [item.embedding for item in response.data]
                
                # Update cache
                for text, embedding in zip(uncached_texts, new_embeddings):
                    cache_key = self._generate_cache_key(text)
                    self.cache.set(cache_key, embedding)
                
                # Track costs
                if self.cost_monitor:
                    self.cost_monitor.add_tokens(response.usage.total_tokens, self.model_name)
                
            except Exception as e:
                self.logger.error(f"Embedding generation failed: {str(e)}")
                raise
        
        # Combine cached and new embeddings
        embeddings = cached_embeddings.copy()
        for i, embedding in enumerate(new_embeddings):
            embeddings.insert(uncached_indices[i], embedding)
        
        return embeddings
    
    async def _call_openai_embeddings(self, texts: List[str]) -> Any:
        """Call OpenAI API for embeddings"""
        response = await self.client.embeddings.create(
            input=texts,
            model=self.model_name
        )
        return response
    
    def _normalize_vector(self, vector: List[float]) -> List[float]:
        """Normalize vector to unit length"""
        vector = np.array(vector, dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm > 0:
            return (vector / norm).tolist()
        return vector.tolist()
    
    def _generate_cache_key(self, text: str) -> str:
        """Generate a unique cache key for a text"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()

class EmbeddingCache:
    """Local cache for embeddings to avoid re-generation"""
    
    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.logger = logging.getLogger(__name__)
    
    def get(self, key: str) -> Optional[List[float]]:
        """Get embedding from cache"""
        cache_file = os.path.join(self.cache_dir, f"{key}.pkl")
        
        if not os.path.exists(cache_file):
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            
            # Check cache expiry
            if time.time() - data['timestamp'] > 7 * 24 * 60 * 60:  # 7 days
                os.remove(cache_file)
                return None
            
            return data['embedding']
            
        except Exception as e:
            self.logger.error(f"Cache read failed: {str(e)}")
            return None
    
    def set(self, key: str, embedding: List[float]) -> None:
        """Store embedding in cache"""
        cache_file = os.path.join(self.cache_dir, f"{key}.pkl")
        
        try:
            data = {
                'embedding': embedding,
                'timestamp': time.time()
            }
            
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
                
        except Exception as e:
            self.logger.error(f"Cache write failed: {str(e)}")

class CostMonitor:
    """Track OpenAI API costs and token usage"""
    
    def __init__(self):
        self.total_tokens = 0
        self.cost_per_1k_tokens = {
            "text-embedding-3-small": 0.00002,
            "text-embedding-3-large": 0.00013,
            "text-embedding-ada-002": 0.0001
        }
        self.total_cost = 0.0
        self.usage_by_model = {}
    
    def add_tokens(self, token_count: int, model: str = "text-embedding-3-large") -> None:
        """Add token usage and update cost"""
        self.total_tokens += token_count
        
        if model not in self.usage_by_model:
            self.usage_by_model[model] = 0
        
        self.usage_by_model[model] += token_count
        
        # Calculate cost
        cost = (token_count / 1000) * self.cost_per_1k_tokens.get(model, 0.00013)
        self.total_cost += cost
    
    def get_report(self) -> Dict[str, Any]:
        """Get cost report"""
        return {
            'total_tokens': self.total_tokens,
            'total_cost': round(self.total_cost, 4),
            'usage_by_model': self.usage_by_model,
            'cost_per_1k_tokens': self.cost_per_1k_tokens
        }