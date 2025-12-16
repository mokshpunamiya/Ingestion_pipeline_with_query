import os
import json
import hashlib
import sqlite3
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime
import uuid

class FileDiscoveryLayer:
    """
    File Discovery Layer - Recursively scan directories and maintain File Registry
    """
    
    def __init__(self, registry_path: str = "file_registry.db"):
        self.registry_path = registry_path
        self.logger = logging.getLogger(__name__)
        self._init_registry()
    
    def _init_registry(self) -> None:
        """Initialize SQLite registry database"""
        conn = sqlite3.connect(self.registry_path)
        cursor = conn.cursor()
        
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS file_registry (
            file_id TEXT PRIMARY KEY,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_type TEXT NOT NULL,
            ingested_on TEXT NOT NULL,
            checksum TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            error_message TEXT,
            last_modified REAL NOT NULL,
            file_size INTEGER NOT NULL
        )
        ''')
        
        conn.commit()
        conn.close()
    
    def discover_files(self, root_dir: str) -> List[Dict[str, Any]]:
        """
        Recursively discover files in directory structure
        
        Args:
            root_dir: Root directory to scan
            
        Returns:
            List of discovered files with metadata
        """
        discovered_files = []
        
        for root, _, files in os.walk(root_dir):
            for file in files:
                file_path = os.path.join(root, file)
                file_ext = os.path.splitext(file)[1].lower()
                
                if file_ext in ['.pdf', '.docx', '.txt', '.html', '.csv', '.ppt', '.pptx', '.jpg', '.png', '.jpeg']:
                    file_info = self._get_file_info(file_path)
                    discovered_files.append(file_info)
        
        return discovered_files
    
    def _get_file_info(self, file_path: str) -> Dict[str, Any]:
        """Get file information and calculate checksum"""
        file_stat = os.stat(file_path)
        checksum = self._calculate_checksum(file_path)
        
        return {
            'file_path': file_path,
            'file_name': os.path.basename(file_path),
            'file_type': os.path.splitext(file_path)[1].lower().lstrip('.'),
            'file_size': file_stat.st_size,
            'last_modified': file_stat.st_mtime,
            'checksum': checksum
        }
    
    def _calculate_checksum(self, file_path: str) -> str:
        """Calculate MD5 checksum for file"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return f"md5:{hash_md5.hexdigest()}"
    
    def get_registry(self) -> List[Dict[str, Any]]:
        """Get all files from registry"""
        conn = sqlite3.connect(self.registry_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM file_registry ORDER BY ingested_on DESC")
        rows = cursor.fetchall()
        
        columns = [description[0] for description in cursor.description]
        registry = [dict(zip(columns, row)) for row in rows]
        
        conn.close()
        return registry
    
    def get_pending_files(self) -> List[Dict[str, Any]]:
        """Get files with pending status"""
        conn = sqlite3.connect(self.registry_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM file_registry WHERE status = 'pending'")
        rows = cursor.fetchall()
        
        columns = [description[0] for description in cursor.description]
        pending_files = [dict(zip(columns, row)) for row in rows]
        
        conn.close()
        return pending_files
    
    def update_file_status(self, file_id: str, status: str, **kwargs) -> None:
        """Update file status in registry"""
        conn = sqlite3.connect(self.registry_path)
        cursor = conn.cursor()
        
        update_fields = {'status': status, 'ingested_on': datetime.now().isoformat()}
        update_fields.update(kwargs)
        
        set_clause = ", ".join([f"{k} = ?" for k in update_fields.keys()])
        values = list(update_fields.values())
        values.append(file_id)
        
        cursor.execute(
            f"UPDATE file_registry SET {set_clause} WHERE file_id = ?",
            values
        )
        
        conn.commit()
        conn.close()
    
    def register_file(self, file_info: Dict[str, Any]) -> str:
        """Register a new file in the registry"""
        file_id = str(uuid.uuid4())
        conn = sqlite3.connect(self.registry_path)
        cursor = conn.cursor()
        
        cursor.execute('''
        INSERT INTO file_registry 
        (file_id, file_name, file_path, file_type, ingested_on, checksum, status, last_modified, file_size)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            file_id,
            file_info['file_name'],
            file_info['file_path'],
            file_info['file_type'],
            datetime.now().isoformat(),
            file_info['checksum'],
            'pending',
            file_info['last_modified'],
            file_info['file_size']
        ))
        
        conn.commit()
        conn.close()
        return file_id
    
    def check_for_updates(self, file_path: str) -> bool:
        """Check if file has been modified since last ingestion"""
        conn = sqlite3.connect(self.registry_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT checksum, last_modified FROM file_registry WHERE file_path = ?",
            (file_path,)
        )
        
        result = cursor.fetchone()
        conn.close()
        
        if not result:
            return True  # File not in registry, needs processing
        
        current_checksum = self._calculate_checksum(file_path)
        current_modified = os.path.getmtime(file_path)
        
        return (current_checksum != result[0]) or (current_modified != result[1])