import logging
from typing import List, Dict
from factory import ChunkerFactory
from loaders.document_loader import DocumentLoader
from utils.metadata import MetadataBuilder

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ChunkingPipeline:
    """
    Pipeline hoàn chỉnh: Load → Chunk → Build Metadata
    """

    def __init__(self, strategy: str = "recursive", custom_config: Dict = None):
        self.chunker = ChunkerFactory.create(strategy, custom_config)
        self.loader = DocumentLoader()
        self.metadata_builder = MetadataBuilder()

    def process_file(self, file_path: str, source_id: str = None) -> List[Dict]:
        """
        Xử lý file hoàn chỉnh

        Returns:
            List[Dict]: Danh sách chunks kèm metadata sẵn sàng cho ES
        """
        logger.info(f"🚀 Bắt đầu xử lý file: {file_path}")

        # Bước 1: Đọc file
        text = self.loader.load(file_path)
        if not text:
            logger.error("❌ Không đọc được nội dung file")
            return []

        # Bước 2: Chia chunk
        chunks = self.chunker.split_text(text)
        logger.info(f"✅ Đã chia thành {len(chunks)} chunks")

        # Bước 3: Build metadata
        results = []
        for idx, chunk in enumerate(chunks):
            metadata = self.metadata_builder.build_chunk_metadata(
                chunk=chunk,
                index=idx,
                total=len(chunks),
                source_file=file_path,
                strategy=self.chunker.get_strategy_name(),
                custom_fields={"source_id": source_id} if source_id else {}
            )

            doc = self.metadata_builder.build_es_document(
                chunk_id=f"{metadata['source_id']}_chunk_{idx:04d}",
                content=chunk,
                metadata=metadata
            )

            results.append(doc)

        return results

    def display_report(self, chunks: List[Dict], preview_only: bool = False):
        """
        preview_only=True: Chỉ hiện 2 chunks đầu (mặc định)
        preview_only=False: Hiện tất cả chunks
        """
        if not chunks:
            print("⚠️ Không có dữ liệu")
            return

        print(f"\n{'=' * 70}")
        print(f"📊 CHUNKING REPORT")
        print(f"{'=' * 70}")
        print(f"✅ Tổng số chunks: {len(chunks)}")

        if chunks:
            lengths = [len(d['content']) for d in chunks]
            print(f"📏 Độ dài: Min={min(lengths)}, Max={max(lengths)}, Avg={sum(lengths) / len(lengths):.0f}")

        # Quyết định số lượng hiển thị
        limit = len(chunks) if not preview_only else 2
        print(f"\n🔍 Hiển thị {limit} chunks:\n")

        for i, doc in enumerate(chunks[:limit]):
            # Hiển thị toàn bộ nội dung (bỏ cắt 300 ký tự)
            print(f"--- Chunk #{i + 1} ({len(doc['content'])} chars) ---")
            print(doc['content'])  # Không cắt nữa
            print(f"{'-' * 40}\n")


def main():
    # === Demo 1: Semantic Chunking với PDF ===
    print("🔹 Demo: Semantic Chunking + PDF\n")
    pipeline_semantic = ChunkingPipeline(
        strategy="semantic",
        custom_config={"breakpoint_threshold_amount": 85}
    )
    results = pipeline_semantic.process_file(
        file_path="/Users/dtroyal/Documents/hdthuenha - tdtung.402.pdf",
        source_id="oracle_doc_12345"
    )
    pipeline_semantic.display_report(results)

    # === Demo 2: Recursive Chunking với TXT ===
    # print("\n🔹 Demo: Recursive Chunking + TXT\n")
    # pipeline_recursive = ChunkingPipeline(
    #     strategy="recursive",
    #     custom_config={"chunk_size": 600, "chunk_overlap": 100}
    # )
    # results = pipeline_recursive.process_file(
    #     file_path="/Users/dtroyal/Documents/hdthuenha - tdtung.402.pdf",
    #     source_id="oracle_doc_67890"
    # )
    # pipeline_recursive.display_report(results)
    #
    # # === Demo 3: Token Chunking ===
    # print("\n🔹 Demo: Token Chunking\n")
    # pipeline_token = ChunkingPipeline(
    #     strategy="token",
    #     custom_config={"chunk_size": 256}
    # )
    # results = pipeline_token.process_file(
    #     file_path="/Users/dtroyal/Documents/test.txt"
    # )
    # pipeline_token.display_report(results)


if __name__ == "__main__":
    main()