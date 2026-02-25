from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from pathlib import Path


class BaseChunker(ABC):
    """
    Abstract Base Class cho tất cả các chiến lược chunking
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.text_splitter = None
        self._initialize()

    @abstractmethod
    def _initialize(self):
        """Khởi tạo text splitter cụ thể"""
        pass

    @abstractmethod
    def split_text(self, text: str) -> List[str]:
        """Chia văn bản thành chunks"""
        pass

    def validate_input(self, text: str) -> bool:
        """Kiểm tra đầu vào"""
        if not text or not isinstance(text, str):
            return False
        if len(text.strip()) == 0:
            return False
        return True

    def get_strategy_name(self) -> str:
        """Trả về tên strategy"""
        return self.__class__.__name__.replace("Chunker", "").lower()

    def create_metadata(self, chunk: str, index: int, total: int, source_id: str) -> Dict:
        """Tạo metadata chuẩn cho Elasticsearch"""
        return {
            "source_id": source_id,
            "chunk_index": index,
            "total_chunks": total,
            "chunk_length": len(chunk),
            "strategy": self.get_strategy_name(),
            "config": {k: v for k, v in self.config.items()
                       if not isinstance(v, (list, dict))}  # Loại bỏ object phức tạp
        }