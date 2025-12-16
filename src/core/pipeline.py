import asyncio
import logging
import time
import os
from typing import List, Dict, Any, Optional
from datetime import datetime

from src.ingestion.discovery import FileDiscoveryLayer
from src.ingestion.loader import DocumentLoader
from src.ingestion.cleaner import TextCleaner
from src.ingestion.chunking import ChunkingLayer
from src.storage.embeddings import EmbeddingGenerator
from src.storage.vector_db import VectorStorage
from src.core.audit import IngestionAudit

class IngestionPipeline:
    """
    Complete Ingestion Pipeline - Combines all layers
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Initialize all layers
        self.file_discovery = FileDiscoveryLayer()
        self.document_loader = DocumentLoader()
        self.text_cleaner = TextCleaner()
        self.chunking_layer = ChunkingLayer(config)
        self.embedding_generator = EmbeddingGenerator(config)
        self.vector_storage = VectorStorage(config)
        self.ingestion_audit = IngestionAudit()
    
    async def process_file(self, file_path: str, file_type: str) -> Dict[str, Any]:
        """
        Process a single file through the complete pipeline
        
        Args:
            file_path: Path to the file
            file_type: File extension without dot
            
        Returns:
            Processing result
        """
        start_time = time.time()
        file_id = None
        
        try:
            # Get file info and check if already processed
            file_info = self.file_discovery._get_file_info(file_path)
            file_id = self.file_discovery.register_file(file_info)
            
            # Check if file needs processing (new or updated)
            if not self.file_discovery.check_for_updates(file_path):
                self.logger.info(f"File {file_path} already processed, skipping")
                self.ingestion_audit.log_ingestion(
                    file_id, file_info['file_name'], 0, False, 0, 'skipped'
                )
                return {'status': 'skipped', 'message': 'File already processed'}
            
            # Update status to processing
            self.file_discovery.update_file_status(file_id, 'processing')
            
            # 1. Document Loading
            self.logger.info(f"Loading document: {file_path}")
            pages = self.document_loader.load_document(file_path, file_type)
            
            # 2. Text Cleaning
            self.logger.info("Cleaning text")
            cleaned_pages = self.text_cleaner.batch_clean(pages)
            
            # 3. Chunking
            self.logger.info("Creating chunks")
            chunks = self.chunking_layer.hierarchical_chunking(cleaned_pages)
            
            # 4. Embedding Generation
            self.logger.info("Generating embeddings")
            chunks_with_embeddings = await self.embedding_generator.generate_embeddings(chunks)
            
            # 5. Vector Storage
            self.logger.info("Storing in vector database")
            storage_result = self.vector_storage.store_embeddings(chunks_with_embeddings)
            
            # 6. Create hybrid index
            self.logger.info("Creating hybrid index")
            index_result = self.vector_storage.create_hybrid_index(chunks_with_embeddings)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Update file status to completed
            self.file_discovery.update_file_status(file_id, 'completed')
            
            # Log successful ingestion
            self.ingestion_audit.log_ingestion(
                file_id,
                file_info['file_name'],
                len(chunks),
                storage_result['status'] == 'success',
                processing_time,
                'success'
            )
            
            return {
                'status': 'success',
                'file_id': file_id,
                'file_name': file_info['file_name'],
                'chunks_created': len(chunks),
                'processing_time': processing_time,
                'storage_result': storage_result,
                'index_result': index_result
            }
            
        except Exception as e:
            self.logger.error(f"File processing failed: {str(e)}")
            
            # Update file status to failed
            if file_id:
                self.file_discovery.update_file_status(file_id, 'failed', error_message=str(e))
                self.ingestion_audit.log_ingestion(
                    file_id,
                    file_info['file_name'] if 'file_info' in locals() else 'unknown',
                    0,
                    False,
                    time.time() - start_time,
                    'failed',
                    str(e)
                )
            
            raise
    
    async def batch_process_files(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Process multiple files in batch
        
        Args:
            file_paths: List of file paths
            
        Returns:
            List of processing results
        """
        results = []
        
        for file_path in file_paths:
            try:
                file_type = os.path.splitext(file_path)[1].lower()
                result = await self.process_file(file_path, file_type)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Batch processing failed for {file_path}: {str(e)}")
                results.append({
                    'status': 'error',
                    'file_path': file_path,
                    'error': str(e)
                })
        
        return results
    
    def get_audit_logs(self, file_id: str = None, limit: int = 100) -> List[Dict[str, Any]]:
        """Get ingestion audit logs"""
        return self.ingestion_audit.get_audit_logs(file_id, limit)
    
    def get_ingestion_stats(self) -> Dict[str, Any]:
        """Get overall ingestion statistics"""
        return self.ingestion_audit.get_ingestion_stats()