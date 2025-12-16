import sqlite3
import logging
from datetime import datetime
import json
from typing import Dict, Any, List

class IngestionAudit:
    """
    Ingestion Audit Logs - Maintain processing logs
    """
    
    def __init__(self, audit_db: str = "ingestion_audit.db"):
        self.audit_db = audit_db
        self.logger = logging.getLogger(__name__)
        self._init_audit_db()
    
    def _init_audit_db(self) -> None:
        """Initialize SQLite audit database"""
        conn = sqlite3.connect(self.audit_db)
        cursor = conn.cursor()
        
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS ingestion_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id TEXT NOT NULL,
            file_name TEXT NOT NULL,
            chunks_created INTEGER NOT NULL,
            embeddings_stored BOOLEAN NOT NULL,
            time_taken_sec REAL NOT NULL,
            status TEXT NOT NULL,
            error_message TEXT,
            metadata JSON,
            created_at TEXT NOT NULL
        )
        ''')
        
        conn.commit()
        conn.close()
    
    def log_ingestion(self, file_id: str, file_name: str, chunks_created: int, 
                    embeddings_stored: bool, time_taken: float, 
                    status: str, error_message: str = None, 
                    metadata: Dict[str, Any] = None) -> None:
        """
        Log ingestion process
        
        Args:
            file_id: Unique file identifier
            file_name: Name of the file
            chunks_created: Number of chunks created
            embeddings_stored: Whether embeddings were stored
            time_taken: Time taken in seconds
            status: Processing status
            error_message: Optional error message
            metadata: Additional metadata
        """
        conn = sqlite3.connect(self.audit_db)
        cursor = conn.cursor()
        
        cursor.execute('''
        INSERT INTO ingestion_logs 
        (file_id, file_name, chunks_created, embeddings_stored, time_taken_sec, status, error_message, metadata, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            file_id,
            file_name,
            chunks_created,
            embeddings_stored,
            time_taken,
            status,
            error_message,
            json.dumps(metadata) if metadata else None,
            datetime.now().isoformat()
        ))
        
        conn.commit()
        conn.close()
    
    def get_audit_logs(self, file_id: str = None, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get ingestion audit logs
        
        Args:
            file_id: Optional file ID to filter by
            limit: Maximum number of logs to return
            
        Returns:
            List of audit log entries
        """
        conn = sqlite3.connect(self.audit_db)
        cursor = conn.cursor()
        
        query = "SELECT * FROM ingestion_logs"
        params = []
        
        if file_id:
            query += " WHERE file_id = ?"
            params.append(file_id)
        
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        columns = [description[0] for description in cursor.description]
        logs = [dict(zip(columns, row)) for row in rows]
        
        # Convert metadata from JSON
        for log in logs:
            if log['metadata']:
                try:
                    log['metadata'] = json.loads(log['metadata'])
                except:
                    log['metadata'] = {}
        
        conn.close()
        return logs
    
    def get_file_ingestion_history(self, file_id: str) -> List[Dict[str, Any]]:
        """
        Get ingestion history for a specific file
        
        Args:
            file_id: File ID to query
            
        Returns:
            List of ingestion logs for the file
        """
        return self.get_audit_logs(file_id=file_id)
    
    def get_ingestion_stats(self) -> Dict[str, Any]:
        """
        Get overall ingestion statistics
        
        Returns:
            Dictionary of ingestion statistics
        """
        conn = sqlite3.connect(self.audit_db)
        cursor = conn.cursor()
        
        cursor.execute('''
        SELECT 
            COUNT(*) as total_ingestions,
            SUM(chunks_created) as total_chunks,
            AVG(time_taken_sec) as avg_time_per_file,
            SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) as successful_ingestions,
            SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed_ingestions
        FROM ingestion_logs
        ''')
        
        stats = dict(zip([col[0] for col in cursor.description], cursor.fetchone()))
        conn.close()
        
        return stats