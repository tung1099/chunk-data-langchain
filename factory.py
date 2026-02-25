import logging
from typing import Dict, Any, Optional
from strategies import CHUNKER_REGISTRY
from base import BaseChunker
from config import DEFAULT_CONFIGS

logger = logging.getLogger(__name__)


class ChunkerFactory:
    """
    Factory để tạo chunker theo strategy
    """

    @staticmethod
    def create(
            strategy: str,
            custom_config: Optional[Dict[str, Any]] = None
    ) -> BaseChunker:
        """
        Tạo instance chunker theo strategy

        Args:
            strategy: Tên strategy (recursive, semantic, token, ...)
            custom_config: Cấu hình override (optional)

        Returns:
            BaseChunker instance
        """
        strategy = strategy.lower()

        if strategy not in CHUNKER_REGISTRY:
            available = list(CHUNKER_REGISTRY.keys())
            raise ValueError(
                f"Strategy '{strategy}' không hỗ trợ. "
                f"Các strategy available: {available}"
            )

        # Merge default config với custom config
        default_config = DEFAULT_CONFIGS.get(strategy, {})
        final_config = {**default_config, **(custom_config or {})}

        logger.info(f"🔧 Tạo chunker: {strategy} với config: {final_config}")

        chunker_class = CHUNKER_REGISTRY[strategy]
        return chunker_class(config=final_config)