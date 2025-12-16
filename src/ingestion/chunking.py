import re
import os
import logging
import math
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
from src.config.settings import settings

class ChunkingLayer:
    """
    Chunking Layer - Hierarchical Recursive Chunking + Sliding Windows
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {
            'WINDOW_SIZE': 1200,  # Set within 800-1500 limit
            'STRIDE': 600,     # 50% overlap
            'MIN_CHUNK_SIZE': 800,
            'MAX_CHUNK_SIZE': 1500,
            'PRIMARY_SEGMENTATION': False, # Disabled
            'SECONDARY_RECURSIVE': False,  # Disabled
            'SLIDING_WINDOW': True
        }
        
        self.logger = logging.getLogger(__name__)
        self.tokenizer = self._get_tokenizer()
    
    def _get_tokenizer(self):
        """Get tokenizer for token counting"""
        try:
            from transformers import AutoTokenizer
            return AutoTokenizer.from_pretrained("gpt2")
        except:
            self.logger.warning("Transformers not available, using simple tokenizer")
            return self._simple_tokenizer
    
    def _simple_tokenizer(self, text: str) -> List[str]:
        """Simple tokenizer for token counting"""
        return text.split()
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        if hasattr(self.tokenizer, 'encode'):
            return len(self.tokenizer.encode(text))
        else:
            return len(self._simple_tokenizer(text))
    
    def hierarchical_chunking(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Perform hierarchical recursive chunking with sliding windows
        
        Args:
            pages: List of page data from DocumentLoader
            
        Returns:
            List of chunks with rich metadata
        """
        all_chunks = []
        
        # First, combine all pages into a single document
        full_document = self._combine_pages(pages)
        
        # Primary segmentation (top-level structural chunking)
        if self.config['PRIMARY_SEGMENTATION']:
            primary_chunks = self._primary_segmentation(full_document)
        else:
            primary_chunks = [full_document]
        
        # Secondary recursive splitting
        if self.config['SECONDARY_RECURSIVE']:
            secondary_chunks = []
            for chunk in primary_chunks:
                if self.count_tokens(chunk['text']) > self.config['MAX_CHUNK_SIZE']:
                    recursive_chunks = self._recursive_split(chunk)
                    secondary_chunks.extend(recursive_chunks)
                else:
                    secondary_chunks.append(chunk)
        else:
            secondary_chunks = primary_chunks
        
        # Sliding window context
        if self.config['SLIDING_WINDOW']:
            final_chunks = []
            for chunk in secondary_chunks:
                window_chunks = self._apply_sliding_window(chunk)
                final_chunks.extend(window_chunks)
        else:
            final_chunks = secondary_chunks
        
        # Add metadata and filter by size
        enriched_chunks = []
        for i, chunk in enumerate(final_chunks):
            chunk_size = self.count_tokens(chunk['text'])
            
            if (self.config['MIN_CHUNK_SIZE'] <= chunk_size <= self.config['MAX_CHUNK_SIZE']) or (i == 0 and chunk_size <= self.config['MAX_CHUNK_SIZE']):
                enriched_chunk = self._add_metadata(chunk, i, len(final_chunks))
                enriched_chunks.append(enriched_chunk)
            elif chunk_size < self.config['MIN_CHUNK_SIZE'] and i > 0:
                # Merge with previous chunk if too small
                enriched_chunks[-1]['text'] += ' ' + chunk['text']
                enriched_chunks[-1]['metadata']['chunk_size'] = self.count_tokens(enriched_chunks[-1]['text'])
            elif chunk_size > self.config['MAX_CHUNK_SIZE']:
                # Split further if still too large
                split_chunks = self._split_large_chunk(chunk)
                enriched_chunks.extend(split_chunks)
        
        return enriched_chunks
    
    def _combine_pages(self, pages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Combine all pages into a single document"""
        full_text = []
        section_headers = []
        tables = []
        
        for page in pages:
            full_text.append(page['text'])
            section_headers.extend(page['section_headers'])
            tables.extend(page.get('tables', []))
        
        return {
            'text': '\n\n'.join(full_text),
            'section_headers': list(set(section_headers)),
            'tables': tables,
            'page_count': len(pages)
        }
    
    def _primary_segmentation(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Primary segmentation based on structural boundaries"""
        text = document['text']
        segments = []
        current_segment = []
        current_size = 0
        
        # Define segmentation patterns
        patterns = [
            (r'^\d+\.\s+.*', 'numbered_section'),
            (r'^Chapter\s+.*', 'chapter'),
            (r'^Section\s+.*', 'section'),
            (r'^[A-Z][A-Za-z ]+:$', 'header'),
            (r'^[A-Z][A-Za-z ]+$', 'title')
        ]
        
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            line_size = self.count_tokens(line)
            
            # Check if line matches any segmentation pattern
            is_boundary = False
            for pattern, _ in patterns:
                if re.match(pattern, line, re.IGNORECASE | re.MULTILINE):
                    is_boundary = True
                    break
            
            # If boundary and current segment is large enough, save it
            if is_boundary and current_size > 100:  # Minimum segment size
                segment_text = '\n'.join(current_segment)
                segments.append({
                    'text': segment_text,
                    'boundary_type': 'section',
                    'boundary_text': line,
                    'size': current_size
                })
                current_segment = []
                current_size = 0
            
            current_segment.append(line)
            current_size += line_size
        
        # Add remaining text as final segment
        if current_segment:
            segment_text = '\n'.join(current_segment)
            segments.append({
                'text': segment_text,
                'boundary_type': 'final',
                'boundary_text': None,
                'size': current_size
            })
        
        return segments
    
    def _recursive_split(self, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Recursively split large chunks"""
        text = chunk['text']
        chunks = []
        current_chunk = []
        current_size = 0
        
        # Split by paragraphs first
        paragraphs = re.split(r'\n\n+', text)
        
        for paragraph in paragraphs:
            para_size = self.count_tokens(paragraph)
            
            if current_size + para_size > self.config['MAX_CHUNK_SIZE']:
                if current_chunk:
                    chunks.append({
                        'text': '\n\n'.join(current_chunk),
                        'size': current_size
                    })
                    current_chunk = [paragraph]
                    current_size = para_size
                else:
                    # Paragraph is too large, split by sentences
                    sentence_chunks = self._split_by_sentences(paragraph)
                    chunks.extend(sentence_chunks)
            else:
                current_chunk.append(paragraph)
                current_size += para_size
        
        # Add remaining
        if current_chunk:
            chunks.append({
                'text': '\n\n'.join(current_chunk),
                'size': current_size
            })
        
        return chunks
    
    def _split_by_sentences(self, text: str) -> List[Dict[str, Any]]:
        """Split text by sentences"""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = self.count_tokens(sentence)
            
            if current_size + sentence_size > self.config['MAX_CHUNK_SIZE']:
                if current_chunk:
                    chunks.append({
                        'text': ' '.join(current_chunk),
                        'size': current_size
                    })
                    current_chunk = [sentence]
                    current_size = sentence_size
                else:
                    # Sentence is too large, split by tokens
                    token_chunks = self._split_by_tokens(sentence)
                    chunks.extend(token_chunks)
            else:
                current_chunk.append(sentence)
                current_size += sentence_size
        
        if current_chunk:
            chunks.append({
                'text': ' '.join(current_chunk),
                'size': current_size
            })
        
        return chunks
    
    def _split_by_tokens(self, text: str, max_tokens: int = 500) -> List[Dict[str, Any]]:
        """Split text by tokens (last fallback)"""
        tokens = self.tokenizer.encode(text) if hasattr(self.tokenizer, 'encode') else text.split()
        chunks = []
        
        for i in range(0, len(tokens), max_tokens):
            chunk_tokens = tokens[i:i + max_tokens]
            chunk_text = self.tokenizer.decode(chunk_tokens) if hasattr(self.tokenizer, 'decode') else ' '.join(chunk_tokens)
            chunks.append({
                'text': chunk_text,
                'size': len(chunk_tokens)
            })
        
        return chunks
    
    def _apply_sliding_window(self, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Apply sliding window to create overlapping chunks"""
        text = chunk['text']
        window_size = self.config['WINDOW_SIZE']
        stride = self.config['STRIDE']
        
        tokens = self.tokenizer.encode(text) if hasattr(self.tokenizer, 'encode') else text.split()
        chunks = []
        
        for i in range(0, len(tokens), stride):
            window_tokens = tokens[i:i + window_size]
            window_text = self.tokenizer.decode(window_tokens) if hasattr(self.tokenizer, 'decode') else ' '.join(window_tokens)
            
            chunks.append({
                'text': window_text,
                'window_start': i,
                'window_end': min(i + window_size, len(tokens)),
                'overlap': i > 0
            })
        
        return chunks
    
    def _add_metadata(self, chunk: Dict[str, Any], chunk_index: int, total_chunks: int) -> Dict[str, Any]:
        """Add rich metadata to chunk"""
        return {
            'chunk_id': f"chunk_{chunk_index}",
            'text': chunk['text'],
            'metadata': {
                'chunk_id': f"chunk_{chunk_index}",
                'file_id': chunk.get('file_id', 'unknown'),
                'file_name': chunk.get('file_name', 'unknown'),
                'page_start': chunk.get('page_start', 1),
                'page_end': chunk.get('page_end', 1),
                'chunk_index': chunk_index,
                'total_chunks': total_chunks,
                'heading': chunk.get('heading', ''),
                'created_at': chunk.get('created_at', ''),
                'source': chunk.get('source', ''),
                'version': chunk.get('version', 'v1.0'),
                'embedding_model': settings.azure.embedding_deployment,
                'checksum': chunk.get('checksum', ''),
                'tags': chunk.get('tags', []),
                'chunk_size': self.count_tokens(chunk['text'])
            }
        }
    
    def _split_large_chunk(self, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split chunks that are still too large after processing"""
        text = chunk['text']
        chunks = []
        
        # Split by paragraphs
        paragraphs = re.split(r'\n\n+', text)
        current_chunk = []
        current_size = 0
        
        for paragraph in paragraphs:
            para_size = self.count_tokens(paragraph)
            
            if current_size + para_size > self.config['MAX_CHUNK_SIZE']:
                if current_chunk:
                    chunks.append({
                        'text': '\n\n'.join(current_chunk),
                        'size': current_size
                    })
                    current_chunk = [paragraph]
                    current_size = para_size
                else:
                    # Paragraph is too large, split by sentences
                    sentence_chunks = self._split_by_sentences(paragraph)
                    chunks.extend(sentence_chunks)
            else:
                current_chunk.append(paragraph)
                current_size += para_size
        
        if current_chunk:
            chunks.append({
                'text': '\n\n'.join(current_chunk),
                'size': current_size
            })
        
        # Add metadata to split chunks
        enriched_chunks = []
        for i, split_chunk in enumerate(chunks):
            enriched_chunk = self._add_metadata(split_chunk, i, len(chunks))
            enriched_chunks.append(enriched_chunk)
        
        return enriched_chunks