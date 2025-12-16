import os
import docx
try:
    import textract
except ImportError:
    textract = None
from pypdf import PdfReader
from bs4 import BeautifulSoup
import pandas as pd
import logging
from typing import List, Dict, Any, Optional, Tuple
import re
import json

class DocumentLoader:
    """
    Document Loading Layer - Extract clean text with page numbers + structure
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.supported_formats = {
            '.pdf': self._load_pdf,
            '.docx': self._load_docx,
            '.txt': self._load_txt,
            '.html': self._load_html,
            '.csv': self._load_csv,
            '.ppt': self._load_ppt,
            '.pptx': self._load_pptx,
            '.jpg': self._load_image,
            '.png': self._load_image,
            '.jpeg': self._load_image
        }
    
    def load_document(self, file_path: str, file_type: str) -> List[Dict[str, Any]]:
        """
        Load document and extract structured content
        
        Args:
            file_path: Path to the document
            file_type: File extension without dot
            
        Returns:
            List of page/section data
        """
        if file_type not in self.supported_formats:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        loader = self.supported_formats[file_type]
        return loader(file_path)
    
    def _load_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """Load PDF documents with pypdf"""
        pages = []
        try:
            reader = PdfReader(file_path)
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                pages.append({
                    'page_number': page_num + 1,
                    'text': text,
                    'section_headers': self._extract_section_headers(text),
                    'tables': [],
                    'raw_markdown': self._convert_to_markdown(text)
                })
            return pages
            
        except Exception as e:
            self.logger.error(f"Failed to load PDF with pypdf: {str(e)}")
            return []
    
    def _load_docx(self, file_path: str) -> List[Dict[str, Any]]:
        """Load DOCX documents"""
        doc = docx.Document(file_path)
        pages = []
        
        full_text = []
        for para in doc.paragraphs:
            full_text.append(para.text)
        
        text = '\n'.join(full_text)
        
        pages.append({
            'page_number': 1,
            'text': text,
            'section_headers': self._extract_section_headers(text),
            'tables': self._extract_docx_tables(doc),
            'raw_markdown': self._convert_to_markdown(text)
        })
        
        return pages
    
    def _extract_docx_tables(self, doc) -> List[Dict[str, Any]]:
        """Extract tables from DOCX"""
        tables = []
        for table in doc.tables:
            table_data = []
            for row in table.rows:
                row_data = [cell.text for cell in row.cells]
                table_data.append(row_data)
            
            if table_data:
                tables.append({
                    'data': table_data,
                    'page': 1
                })
        
        return tables
    
    def _load_txt(self, file_path: str) -> List[Dict[str, Any]]:
        """Load TXT documents"""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        return [{
            'page_number': 1,
            'text': text,
            'section_headers': self._extract_section_headers(text),
            'tables': [],
            'raw_markdown': self._convert_to_markdown(text)
        }]
    
    def _load_html(self, file_path: str) -> List[Dict[str, Any]]:
        """Load HTML documents"""
        with open(file_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        soup = BeautifulSoup(html_content, 'html.parser')
        text = soup.get_text()
        
        return [{
            'page_number': 1,
            'text': text,
            'section_headers': self._extract_html_headers(soup),
            'tables': self._extract_html_tables(soup),
            'raw_markdown': self._convert_to_markdown(text)
        }]
    
    def _extract_html_headers(self, soup) -> List[str]:
        """Extract headers from HTML"""
        headers = []
        for tag in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
            for header in soup.find_all(tag):
                headers.append(header.get_text())
        
        return headers
    
    def _extract_html_tables(self, soup) -> List[Dict[str, Any]]:
        """Extract tables from HTML"""
        tables = []
        for table in soup.find_all('table'):
            table_data = []
            for row in table.find_all('tr'):
                row_data = [cell.get_text() for cell in row.find_all(['td', 'th'])]
                table_data.append(row_data)
            
            if table_data:
                tables.append({
                    'data': table_data,
                    'page': 1
                })
        
        return tables
    
    def _load_csv(self, file_path: str) -> List[Dict[str, Any]]:
        """Load CSV documents"""
        df = pd.read_csv(file_path)
        text = df.to_string()
        
        return [{
            'page_number': 1,
            'text': text,
            'section_headers': [],
            'tables': [{'data': df.values.tolist(), 'page': 1}],
            'raw_markdown': self._convert_to_markdown(text)
        }]
    
    def _load_ppt(self, file_path: str) -> List[Dict[str, Any]]:
        """Load PPT documents (using textract)"""
        if not textract:
            self.logger.warning(f"Textract not installed, cannot load {file_path}")
            return [{
                'page_number': 1,
                'text': "Error: Textract library needed for PPT files.",
                'section_headers': [],
                'tables': [],
                'raw_markdown': ""
            }]
            
        text = textract.process(file_path).decode('utf-8')
        return [{
            'page_number': 1,
            'text': text,
            'section_headers': self._extract_section_headers(text),
            'tables': [],
            'raw_markdown': self._convert_to_markdown(text)
        }]
    
    def _load_pptx(self, file_path: str) -> List[Dict[str, Any]]:
        """Load PPTX documents (using textract)"""
        if not textract:
            self.logger.warning(f"Textract not installed, cannot load {file_path}")
            return [{
                'page_number': 1,
                'text': "Error: Textract library needed for PPTX files.",
                'section_headers': [],
                'tables': [],
                'raw_markdown': ""
            }]

        text = textract.process(file_path).decode('utf-8')
        return [{
            'page_number': 1,
            'text': text,
            'section_headers': self._extract_section_headers(text),
            'tables': [],
            'raw_markdown': self._convert_to_markdown(text)
        }]
    
    def _load_image(self, file_path: str) -> List[Dict[str, Any]]:
        """Load image documents with OCR"""
        try:
            import pytesseract
            from PIL import Image
            
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image)
            
            return [{
                'page_number': 1,
                'text': text,
                'section_headers': [],
                'tables': [],
                'raw_markdown': self._convert_to_markdown(text)
            }]
        except Exception as e:
            self.logger.error(f"OCR failed for image {file_path}: {str(e)}")
            return [{
                'page_number': 1,
                'text': "",
                'section_headers': [],
                'tables': [],
                'raw_markdown': ""
            }]
    
    def _extract_section_headers(self, text: str) -> List[str]:
        """Extract section headers from text using regex"""
        headers = []
        patterns = [
            r'^\d+\.\s+.*',  # Numbered sections
            r'^Chapter\s+.*',  # Chapters
            r'^Section\s+.*',  # Sections
            r'^[A-Z][A-Za-z ]+:$',  # ALL CAPS headers
            r'^[A-Z][A-Za-z ]+$'  # Title case headers
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            headers.extend(matches)
        
        return headers
    
    def _convert_to_markdown(self, text: str) -> str:
        """Convert text to markdown format"""
        # Normalize bullet points
        text = re.sub(r'[\u2022•\-*] ', '- ', text)
        
        # Convert headers
        lines = text.split('\n')
        markdown_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                markdown_lines.append(line)
                continue
            
            # Check for header patterns
            if re.match(r'^[A-Z][A-Za-z ]+:$', line):
                markdown_lines.append(f"## {line}")
            elif re.match(r'^\d+\.\s+.*', line):
                markdown_lines.append(f"1. {line.split('. ', 1)[1] if '. ' in line else line}")
            else:
                markdown_lines.append(line)
        
        return '\n'.join(markdown_lines)