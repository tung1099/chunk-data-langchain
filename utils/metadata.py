from typing import Dict, Any, List
from datetime import datetime
from pathlib import Path


class MetadataBuilder:
    """
    Xây dựng metadata chuẩn cho Elasticsearch
    """

    @staticmethod
    def build_chunk_metadata(
            chunk: str,
            index: int,
            total: int,
            source_file: str,
            strategy: str,
            custom_fields: Dict[str, Any] = None
    ) -> Dict:
        """
        Tạo metadata cho một chunk

        Returns:
            Dict format sẵn sàng cho Elasticsearch
        """
        path = Path(source_file)

        metadata = {
            "source_file": str(path.absolute()),
            "source_filename": path.name,
            "source_id": path.stem,
            "chunk_index": index,
            "total_chunks": total,
            "chunk_length": len(chunk),
            "strategy": strategy,
            "created_at": datetime.utcnow().isoformat(),
            "language": "vi",  # Có thể auto-detect
        }

        if custom_fields:
            metadata.update(custom_fields)

        return metadata

    @staticmethod
    def build_es_document(
            chunk_id: str,
            content: str,
            metadata: Dict[str, Any],
            embedding: List[float] = None
    ) -> Dict:
        """
        Build document hoàn chỉnh cho Elasticsearch

        Returns:
            Dict format để index vào ES
        """
        doc = {
            "id": chunk_id,
            "content": content,
            "metadata": metadata,
        }

        if embedding:
            doc["embedding"] = embedding

        return doc