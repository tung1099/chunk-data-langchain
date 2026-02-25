from typing import List, Dict, Any, Optional
import logging
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import HuggingFaceEmbeddings
from base import BaseChunker
from config import EMBEDDING_CACHE

logger = logging.getLogger(__name__)


class SemanticChunkerStrategy(BaseChunker):
    """
    Chunking theo ngữ nghĩa sử dụng embedding
    """

    def _initialize(self):
        model_name = self.config.get("embedding_model", "all-MiniLM-L6-v2")

        # Cache embedding model để tránh reload
        if model_name not in EMBEDDING_CACHE:
            logger.info(f"📦 Đang tải embedding model: {model_name}")
            EMBEDDING_CACHE[model_name] = HuggingFaceEmbeddings(model_name=model_name)

        self.embeddings = EMBEDDING_CACHE[model_name]

        self.text_splitter = SemanticChunker(
            embeddings=self.embeddings,
            breakpoint_threshold_type=self.config.get("breakpoint_threshold_type", "percentile"),
            breakpoint_threshold_amount=self.config.get("breakpoint_threshold_amount", 90)
        )
        logger.info("✅ Semantic Chunker đã sẵn sàng")

    def split_text(self, text: str) -> List[str]:
        if not self.validate_input(text):
            return []

        docs = self.text_splitter.create_documents([text])
        return [doc.page_content.strip() for doc in docs if doc.page_content.strip()]