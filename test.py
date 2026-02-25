import os
import re
import logging
from typing import List, Optional, Union, Dict, Any
from enum import Enum
from pathlib import Path

# LangChain imports
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    SentenceTransformersTokenTextSplitter,
    NLTKTextSplitter,
    SpacyTextSplitter,
    MarkdownHeaderTextSplitter,
    HTMLHeaderTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import HuggingFaceEmbeddings, OpenAIEmbeddings
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredHTMLLoader,
)
from langchain_core.documents import Document

# Optional imports with fallback
try:
    import nltk

    nltk.download('punkt', quiet=True)
except ImportError:
    pass

try:
    import spacy
except ImportError:
    pass

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ChunkingStrategy(Enum):
    """Các chiến lược chunking hỗ trợ"""
    RECURSIVE = "recursive"  # Mặc định, cân bằng tốt
    CHARACTER = "character"  # Đơn giản theo ký tự
    TOKEN = "token"  # Theo token (LLM-aware)
    SENTENCE_TRANSFORMERS = "sentence_transformers"  # Token + sentence transformers
    SEMANTIC = "semantic"  # Theo ngữ nghĩa (embedding-based)
    NLTK = "nltk"  # Tách câu dùng NLTK
    SPACY = "spacy"  # Tách câu dùng spaCy
    MARKDOWN = "markdown"  # Theo cấu trúc Markdown
    HTML = "html"  # Theo cấu trúc HTML


class MultiStrategyChunker:
    """
    Hệ thống chunking đa chiến lược, hỗ trợ đọc file PDF/TXT/MD/HTML
    """

    # Cấu hình mặc định cho từng strategy
    DEFAULT_CONFIGS = {
        ChunkingStrategy.RECURSIVE: {
            "chunk_size": 500,
            "chunk_overlap": 50,
            "separators": ["\n\n", "\n", ". ", " ", ""]
        },
        ChunkingStrategy.CHARACTER: {
            "chunk_size": 500,
            "chunk_overlap": 50,
            "separator": "\n\n"
        },
        ChunkingStrategy.TOKEN: {
            "chunk_size": 512,
            "chunk_overlap": 50,
            "encoding_name": "cl100k_base"  # OpenAI encoding
        },
        ChunkingStrategy.SENTENCE_TRANSFORMERS: {
            "chunk_size": 512,
            "chunk_overlap": 50,
            "model_name": "sentence-transformers/all-mpnet-base-v2"
        },
        ChunkingStrategy.SEMANTIC: {
            "breakpoint_threshold_type": "percentile",
            "breakpoint_threshold_amount": 90,
            "embedding_model": "all-MiniLM-L6-v2"
        },
        ChunkingStrategy.NLTK: {
            "chunk_size": 500,
            "chunk_overlap": 50
        },
        ChunkingStrategy.SPACY: {
            "chunk_size": 500,
            "chunk_overlap": 50,
            "pipeline": "en_core_web_sm"
        },
        ChunkingStrategy.MARKDOWN: {
            "headers_to_split_on": [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")],
            "strip_headers": False
        },
        ChunkingStrategy.HTML: {
            "headers_to_split_on": [("h1", "Header 1"), ("h2", "Header 2"), ("h3", "Header 3")],
            "strip_headers": False
        }
    }

    def __init__(
            self,
            strategy: Union[str, ChunkingStrategy] = "recursive",
            custom_config: Optional[Dict[str, Any]] = None
    ):
        """
        Khởi tạo chunker với strategy và cấu hình tùy chỉnh

        Args:
            strategy: Tên strategy hoặc enum ChunkingStrategy
            custom_config: Dict cấu hình override cho strategy (optional)
        """
        self.strategy = ChunkingStrategy(strategy) if isinstance(strategy, str) else strategy
        self.config = {**self.DEFAULT_CONFIGS[self.strategy], **(custom_config or {})}
        self.text_splitter = None
        self.embeddings = None

        self._initialize_splitter()

    def _initialize_splitter(self):
        """Khởi tạo text splitter theo strategy"""
        logger.info(f"🔄 Khởi tạo splitter: {self.strategy.value}")

        try:
            if self.strategy == ChunkingStrategy.RECURSIVE:
                self.text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.config["chunk_size"],
                    chunk_overlap=self.config["chunk_overlap"],
                    separators=self.config["separators"]
                )

            elif self.strategy == ChunkingStrategy.CHARACTER:
                self.text_splitter = CharacterTextSplitter(
                    separator=self.config["separator"],
                    chunk_size=self.config["chunk_size"],
                    chunk_overlap=self.config["chunk_overlap"]
                )

            elif self.strategy == ChunkingStrategy.TOKEN:
                self.text_splitter = TokenTextSplitter(
                    encoding_name=self.config["encoding_name"],
                    chunk_size=self.config["chunk_size"],
                    chunk_overlap=self.config["chunk_overlap"]
                )

            elif self.strategy == ChunkingStrategy.SENTENCE_TRANSFORMERS:
                self.text_splitter = SentenceTransformersTokenTextSplitter(
                    model_name=self.config["model_name"],
                    chunk_size=self.config["chunk_size"],
                    chunk_overlap=self.config["chunk_overlap"]
                )

            elif self.strategy == ChunkingStrategy.SEMANTIC:
                # Load embedding model cho semantic chunking
                logger.info("📦 Đang tải embedding model cho Semantic Chunker...")
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=self.config["embedding_model"]
                )
                self.text_splitter = SemanticChunker(
                    embeddings=self.embeddings,
                    breakpoint_threshold_type=self.config["breakpoint_threshold_type"],
                    breakpoint_threshold_amount=self.config["breakpoint_threshold_amount"]
                )
                logger.info("✅ Semantic Chunker đã sẵn sàng")

            elif self.strategy == ChunkingStrategy.NLTK:
                self.text_splitter = NLTKTextSplitter(
                    chunk_size=self.config["chunk_size"],
                    chunk_overlap=self.config["chunk_overlap"]
                )

            elif self.strategy == ChunkingStrategy.SPACY:
                self.text_splitter = SpacyTextSplitter(
                    pipeline=self.config["pipeline"],
                    chunk_size=self.config["chunk_size"],
                    chunk_overlap=self.config["chunk_overlap"]
                )

            elif self.strategy == ChunkingStrategy.MARKDOWN:
                self.text_splitter = MarkdownHeaderTextSplitter(
                    headers_to_split_on=self.config["headers_to_split_on"],
                    strip_headers=self.config["strip_headers"]
                )

            elif self.strategy == ChunkingStrategy.HTML:
                self.text_splitter = HTMLHeaderTextSplitter(
                    headers_to_split_on=self.config["headers_to_split_on"],
                    strip_headers=self.config["strip_headers"]
                )

            logger.info(f"✅ Đã khởi tạo {self.strategy.value} splitter")

        except ImportError as e:
            logger.error(f"❌ Thiếu dependency cho {self.strategy.value}: {e}")
            raise
        except Exception as e:
            logger.error(f"❌ Lỗi khởi tạo splitter: {e}")
            raise

    def load_file(self, file_path: str) -> Union[str, List[Document]]:
        """
        Đọc file hỗ trợ nhiều định dạng: .pdf, .txt, .md, .html

        Returns:
            - Với Markdown/HTML: List[Document] (có metadata header)
            - Với PDF/TXT: str (raw text)
        """
        file_path = Path(file_path)
        if not file_path.exists():
            logger.error(f"❌ File không tồn tại: {file_path}")
            return "" if self.strategy not in [ChunkingStrategy.MARKDOWN, ChunkingStrategy.HTML] else []

        ext = file_path.suffix.lower()
        logger.info(f"📄 Đang đọc file: {file_path} (định dạng: {ext})")

        try:
            if ext == ".pdf":
                loader = PyPDFLoader(str(file_path))
                pages = loader.load()
                # Ghép nội dung các trang, giữ metadata page_number
                full_text = "\n\n".join([p.page_content for p in pages])
                return full_text

            elif ext == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
                return loader.load()[0].page_content

            elif ext in [".md", ".markdown"]:
                loader = UnstructuredMarkdownLoader(str(file_path))
                return loader.load()  # Trả về List[Document] với metadata

            elif ext in [".html", ".htm"]:
                loader = UnstructuredHTMLLoader(str(file_path))
                return loader.load()  # Trả về List[Document] với metadata

            else:
                # Fallback: đọc như text thường
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()

        except Exception as e:
            logger.error(f"❌ Lỗi đọc file {file_path}: {e}")
            return "" if self.strategy not in [ChunkingStrategy.MARKDOWN, ChunkingStrategy.HTML] else []

    def process_text(self, text: Union[str, List[Document]]) -> List[str]:
        """
        Chia chunk văn bản theo strategy đã chọn

        Args:
            text: str (raw text) hoặc List[Document] (với Markdown/HTML)

        Returns:
            List[str]: Danh sách các chunk đã được xử lý
        """
        if not text:
            logger.warning("⚠️ Văn bản đầu vào rỗng")
            return []

        try:
            # Xử lý với Markdown/HTML splitter (nhận Document list)
            if self.strategy in [ChunkingStrategy.MARKDOWN, ChunkingStrategy.HTML]:
                if isinstance(text, str):
                    # Convert string sang Document nếu cần
                    text = [Document(page_content=text)]
                docs = self.text_splitter.split_documents(text)
                return [doc.page_content for doc in docs if doc.page_content.strip()]

            # Xử lý với các splitter nhận string
            if isinstance(text, list):
                # Extract content từ Document list
                text = "\n\n".join([doc.page_content for doc in text])

            # SemanticChunker có API khác
            if self.strategy == ChunkingStrategy.SEMANTIC:
                docs = self.text_splitter.create_documents([text])
                return [doc.page_content for doc in docs if doc.page_content.strip()]

            # Các splitter còn lại
            chunks = self.text_splitter.split_text(text)
            return [chunk.strip() for chunk in chunks if chunk.strip()]

        except Exception as e:
            logger.error(f"❌ Lỗi process text: {e}")
            return []

    def process_file(self, file_path: str) -> List[str]:
        """Pipeline đầy đủ: Đọc file → Chia chunk"""
        content = self.load_file(file_path)
        return self.process_text(content)

    def display_chunks(self, chunks: List[str], max_preview: int = 300):
        """Hiển thị thống kê và preview chunks"""
        if not chunks:
            print("⚠️ Không có chunk nào để hiển thị")
            return

        print(f"\n{'=' * 70}")
        print(f"📊 CHUNKING REPORT - Strategy: {self.strategy.value.upper()}")
        print(f"{'=' * 70}")
        print(f"✅ Tổng số chunks: {len(chunks)}")

        if chunks:
            lengths = [len(c) for c in chunks]
            print(f"📏 Độ dài: Min={min(lengths)}, Max={max(lengths)}, Avg={sum(lengths) / len(lengths):.0f}")

        print(f"\n🔍 Preview {min(3, len(chunks))} chunks đầu tiên:\n")

        for i, chunk in enumerate(chunks[:3]):
            preview = chunk[:max_preview] + "..." if len(chunk) > max_preview else chunk
            print(f"--- Chunk #{i + 1} ({len(chunk)} chars) ---")
            print(preview.strip())
            print()

    def get_chunks_with_metadata(self, file_path: str, source_id: Optional[str] = None) -> List[Dict]:
        """
        Trả về chunks kèm metadata chuẩn cho Elasticsearch indexing

        Returns:
            List[Dict]: Format phù hợp để sync sang Elasticsearch
        """
        chunks = self.process_file(file_path)
        source_id = source_id or Path(file_path).stem

        result = []
        for idx, chunk in enumerate(chunks):
            result.append({
                "id": f"{source_id}_chunk_{idx:04d}",
                "content": chunk,
                "metadata": {
                    "source_file": str(file_path),
                    "source_id": source_id,
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "chunk_length": len(chunk),
                    "strategy": self.strategy.value,
                    "config": {k: v for k, v in self.config.items() if k != "embedding_model"}  # Exclude large objects
                }
            })
        return result


def main():
    # === Ví dụ 1: Semantic Chunking với file PDF ===
    print("🔹 Demo: Semantic Chunking + PDF")
    chunker_semantic = MultiStrategyChunker(
        strategy="semantic",
        custom_config={
            "breakpoint_threshold_amount": 85,  # Nhạy hơn với thay đổi ngữ nghĩa
            "embedding_model": "all-MiniLM-L6-v2"
        }
    )
    chunks = chunker_semantic.process_file("/Users/dtroyal/Documents/hdthuenha - tdtung.402.pdf")
    chunker_semantic.display_chunks(chunks)

    # === Ví dụ 2: Token-based Chunking (tối ưu cho OpenAI) ===
    print("\n🔹 Demo: Token Chunking + TXT")
    chunker_token = MultiStrategyChunker(
        strategy="token",
        custom_config={
            "chunk_size": 256,  # Phù hợp với embedding model
            "chunk_overlap": 32,
            "encoding_name": "cl100k_base"
        }
    )
    chunks = chunker_token.process_file("/path/to/article.txt")
    chunker_token.display_chunks(chunks)

    # === Ví dụ 3: Markdown với cấu trúc header ===
    print("\n🔹 Demo: Markdown Header Chunking")
    chunker_md = MultiStrategyChunker(
        strategy="markdown",
        custom_config={
            "headers_to_split_on": [("#", "H1"), ("##", "H2")],
            "strip_headers": False
        }
    )
    chunks = chunker_md.process_file("/path/to/docs.md")
    chunker_md.display_chunks(chunks)

    # === Ví dụ 4: Lấy chunks kèm metadata cho Elasticsearch ===
    print("\n🔹 Demo: Export metadata cho Elasticsearch")
    chunker = MultiStrategyChunker(strategy="recursive")
    docs_for_es = chunker.get_chunks_with_metadata(
        file_path="/path/to/report.pdf",
        source_id="oracle_doc_12345"
    )

    # Format sẵn sàng để sync sang Elasticsearch
    for doc in docs_for_es[:2]:
        print(f"ID: {doc['id']}")
        print(f"Content preview: {doc['content'][:100]}...")
        print(f"Metadata: {doc['metadata']}\n")


if __name__ == "__main__":
    main()