from typing import List, Dict, Any, Optional
from langchain_text_splitters import TokenTextSplitter
from base import BaseChunker


class TokenChunker(BaseChunker):
    """
    Chunking theo token - Tối ưu cho LLM
    """

    def _initialize(self):
        self.text_splitter = TokenTextSplitter(
            encoding_name=self.config.get("encoding_name", "cl100k_base"),
            chunk_size=self.config.get("chunk_size", 512),
            chunk_overlap=self.config.get("chunk_overlap", 50)
        )

    def split_text(self, text: str) -> List[str]:
        if not self.validate_input(text):
            return []

        chunks = self.text_splitter.split_text(text)
        return [chunk.strip() for chunk in chunks if chunk.strip()]