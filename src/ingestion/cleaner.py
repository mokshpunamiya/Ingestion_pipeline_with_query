import re
import logging
from typing import List, Dict, Any
import unicodedata

class TextCleaner:
    """
    Text Cleaning + Normalization Layer
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.header_footer_patterns = [
            r'Page \d+ of \d+',  # Page X of Y
            r'\d+/\d+',  # X/Y page numbers
            r'Confidential',  # Common footer text
            r'©',  # Copyright symbols
            r'\d{4}-\d{2}-\d{2}',  # Dates in footers
            r'\d{1,2}:\d{2}(?:am|pm)?',  # Times
        ]
    
    def clean_text(self, page_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Clean and normalize text from page data
        
        Args:
            page_data: Page data with raw text
            
        Returns:
            Cleaned page data
        """
        text = page_data['text']
        if not text:
            return page_data
        
        # Remove headers and footers
        text = self._remove_headers_footers(text)
        
        # Normalize whitespace
        text = self._normalize_whitespace(text)
        
        # Remove non-UTF characters
        text = self._remove_non_utf(text)
        
        # Normalize bullet structure
        text = self._normalize_bullets(text)
        
        # Convert to markdown (if not already)
        if 'raw_markdown' not in page_data or not page_data['raw_markdown']:
            page_data['raw_markdown'] = self._convert_to_markdown(text)
        else:
            page_data['raw_markdown'] = self._clean_markdown(page_data['raw_markdown'])
        
        # Update text with cleaned version
        page_data['text'] = text
        
        return page_data
    
    def _remove_headers_footers(self, text: str) -> str:
        """Remove headers and footers from text"""
        for pattern in self.header_footer_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.MULTILINE)
        
        # Remove lines that are too short and likely headers/footers
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line and len(line) > 10:  # Minimum length to avoid short lines
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text"""
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove spaces around punctuation
        text = re.sub(r'\s*([.,;!?])\s*', r'\1 ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def _remove_non_utf(self, text: str) -> str:
        """Remove non-UTF characters"""
        return ''.join(char for char in text if char.isprintable() or char.isspace())
    
    def _normalize_bullets(self, text: str) -> str:
        """Normalize bullet point formatting"""
        # Convert various bullet characters to standard markdown bullets
        text = re.sub(r'[\u2022•\-*] ', '- ', text)
        text = re.sub(r'^[\u2022•\-*] ', '- ', text, flags=re.MULTILINE)
        
        # Ensure proper markdown bullet formatting
        lines = text.split('\n')
        normalized_lines = []
        
        for line in lines:
            line = line.strip()
            if line.startswith(('- ', '* ', '+ ')):
                normalized_lines.append(line)
            elif re.match(r'^\d+\.', line):
                normalized_lines.append(line)
            else:
                normalized_lines.append(line)
        
        return '\n'.join(normalized_lines)
    
    def _convert_to_markdown(self, text: str) -> str:
        """Convert plain text to markdown format"""
        # Convert headers
        lines = text.split('\n')
        markdown_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                markdown_lines.append(line)
                continue
            
            # Check for header patterns and convert
            if re.match(r'^[A-Z][A-Za-z ]+:$', line):
                markdown_lines.append(f"## {line}")
            elif re.match(r'^[A-Z][A-Za-z ]+$', line) and len(line.split()) <= 5:
                markdown_lines.append(f"### {line}")
            elif re.match(r'^\d+\.\s+.*', line):
                parts = line.split('. ', 1)
                if len(parts) == 2:
                    markdown_lines.append(f"1. {parts[1]}")
                else:
                    markdown_lines.append(f"1. {line}")
            else:
                markdown_lines.append(line)
        
        return '\n'.join(markdown_lines)
    
    def _clean_markdown(self, markdown: str) -> str:
        """Clean existing markdown text"""
        # Remove duplicate headers
        lines = markdown.split('\n')
        cleaned_lines = []
        prev_header = None
        
        for line in lines:
            if line.startswith('#') and line == prev_header:
                continue  # Skip duplicate header
            cleaned_lines.append(line)
            prev_header = line if line.startswith('#') else None
        
        return '\n'.join(cleaned_lines)
    
    def batch_clean(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Clean multiple pages in batch"""
        cleaned_pages = []
        
        for page in pages:
            try:
                cleaned_page = self.clean_text(page)
                cleaned_pages.append(cleaned_page)
            except Exception as e:
                self.logger.error(f"Failed to clean page: {str(e)}")
                cleaned_pages.append(page)  # Keep original if cleaning fails
        
        return cleaned_pages