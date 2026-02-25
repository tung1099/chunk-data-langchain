from .recursive import RecursiveChunker
from .semantic import SemanticChunkerStrategy
from .token import TokenChunker
from .markdown import MarkdownChunker

# Registry để factory dễ dàng truy cập
CHUNKER_REGISTRY = {
    "recursive": RecursiveChunker,
    "semantic": SemanticChunkerStrategy,
    "token": TokenChunker,
    "markdown": MarkdownChunker,
}

__all__ = ["CHUNKER_REGISTRY", "RecursiveChunker", "SemanticChunkerStrategy",
           "TokenChunker", "MarkdownChunker"]