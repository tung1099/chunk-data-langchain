import logging
from typing import Union, List
from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredHTMLLoader,
)

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Xử lý đọc đa định dạng file
    """

    SUPPORTED_EXTENSIONS = {
        ".pdf": "pdf",
        ".txt": "text",
        ".md": "markdown",
        ".markdown": "markdown",
        ".html": "html",
        ".htm": "html",
    }

    @classmethod
    def load(cls, file_path: str) -> str:
        """
        Đọc file và trả về raw text

        Args:
            file_path: Đường dẫn file

        Returns:
            str: Nội dung văn bản
        """
        path = Path(file_path)

        if not path.exists():
            logger.error(f"❌ File không tồn tại: {file_path}")
            return ""

        ext = path.suffix.lower()
        file_type = cls.SUPPORTED_EXTENSIONS.get(ext)

        logger.info(f"📄 Đang đọc file: {file_path} (type: {file_type or 'unknown'})")

        try:
            if ext == ".pdf":
                loader = PyPDFLoader(str(path))
                pages = loader.load()
                return "\n\n".join([p.page_content for p in pages])

            elif ext == ".txt":
                loader = TextLoader(str(path), encoding="utf-8")
                return loader.load()[0].page_content

            elif ext in [".md", ".markdown"]:
                loader = UnstructuredMarkdownLoader(str(path))
                return "\n\n".join([doc.page_content for doc in loader.load()])

            elif ext in [".html", ".htm"]:
                loader = UnstructuredHTMLLoader(str(path))
                return "\n\n".join([doc.page_content for doc in loader.load()])

            else:
                # Fallback
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()

        except Exception as e:
            logger.error(f"❌ Lỗi đọc file {file_path}: {e}")
            return ""