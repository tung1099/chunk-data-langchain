from typing import Dict, Any

# Cấu hình mặc định cho từng strategy
DEFAULT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "recursive": {
        "chunk_size": 500,
        "chunk_overlap": 50,
        "separators": ["\n\n", "\n", ". ", " ", ""]
    },
    "semantic": {
        "breakpoint_threshold_type": "percentile",
        "breakpoint_threshold_amount": 90,
        "embedding_model": "all-MiniLM-L6-v2"
    },
    "token": {
        "chunk_size": 512,
        "chunk_overlap": 50,
        "encoding_name": "cl100k_base"
    },
    "markdown": {
        "headers_to_split_on": [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")],
        "strip_headers": False
    }
}

# Cấu hình embedding cache
EMBEDDING_CACHE = {}