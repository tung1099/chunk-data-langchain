from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import HuggingFaceEmbeddings
from typing import List, Optional


class TextChunkingProject:
    def __init__(self, strategy: str = "semantic", chunk_size: int = 500, chunk_overlap: int = 50):
        """
        strategy: 'semantic' (tự động theo nghĩa) hoặc 'recursive' (cổ điển theo ký tự)
        """
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if strategy == "semantic":
            print("Đang tải model embedding để phân tích ngữ nghĩa...")
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

            self.text_splitter = SemanticChunker(
                embeddings=embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=90
            )
            print("✅ Đã khởi tạo Semantic Chunker")

        else:
            # Chế độ cũ
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""]
            )

    def load_text_from_file(self, file_path: str) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"Lỗi đọc file: {e}")
            return ""

    def process_text(self, text: str) -> List[str]:
        if self.strategy == "semantic":
            docs = self.text_splitter.create_documents([text])
            return [doc.page_content for doc in docs]
        else:
            return self.text_splitter.split_text(text)

    def display_chunks(self, chunks: List[str]):
        print(f"{'=' * 60}")
        print(f"STRATEGY: {self.strategy.upper()}")
        print(f"{'=' * 60}")
        print(f"Tổng số chunks: {len(chunks)}\n")

        for i, chunk in enumerate(chunks):
            print(f"--- Chunk {i + 1} (Độ dài: {len(chunk)}) ---")
            print(f"{chunk.strip()}\n")


def main():
    project = TextChunkingProject(strategy="semantic")
    raw_text = project.load_text_from_file("/Users/dtroyal/Documents/test.txt")
    chunks = project.process_text(raw_text)

    project.display_chunks(chunks)


if __name__ == "__main__":
    main()