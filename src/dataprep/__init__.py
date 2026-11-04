"""dataprep —— 面向 LLM 预训练的数据准备流水线。

参考: Stanford CS246 guest lecture, "Data Preparation for LLM Pretraining"
(Ruiyang Wang, Anthropic, 2026-03-12)。

流水线:
    Raw Web -> Text Extract -> Dedup -> Heuristic Filters -> Model Filters
            -> Data Mix -> Tokenizer -> Pack & Format -> Ready to train
"""

from .config import Config, load_config
from .io import Doc, Dataset, StageStats, estimate_tokens, read_jsonl, write_jsonl

__all__ = [
    "Config",
    "load_config",
    "Doc",
    "Dataset",
    "StageStats",
    "estimate_tokens",
    "read_jsonl",
    "write_jsonl",
    "__version__",
]

__version__ = "0.1.0"
