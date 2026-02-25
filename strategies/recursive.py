from typing import List, Dict, Any, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from base import BaseChunker


class RecursiveChunker(BaseChunker):
    """
    Chunking theo ký tự đệ quy - Khuyến nghị mặc định
    """

    def _initialize(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.get("chunk_size", 500),
            chunk_overlap=self.config.get("chunk_overlap", 50),
            separators=self.config.get("separators", ["\n\n", "\n", ". ", " ", ""])
        )

    def split_text(self, text: str) -> List[str]:
        if not self.validate_input(text):
            return []

        chunks = self.text_splitter.split_text(text)
        return [chunk.strip() for chunk in chunks if chunk.strip()]