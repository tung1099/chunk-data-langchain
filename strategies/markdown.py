from typing import List, Dict, Any, Optional
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document
from base import BaseChunker


class MarkdownChunker(BaseChunker):
    """
    Chunking theo cấu trúc Markdown header
    """

    def _initialize(self):
        self.text_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.config.get(
                "headers_to_split_on",
                [("#", "H1"), ("##", "H2"), ("###", "H3")]
            ),
            strip_headers=self.config.get("strip_headers", False)
        )

    def split_text(self, text: str) -> List[str]:
        if not self.validate_input(text):
            return []

        # Markdown splitter nhận Document list
        doc = Document(page_content=text)
        docs = self.text_splitter.split_documents([doc])

        return [doc.page_content.strip() for doc in docs if doc.page_content.strip()]