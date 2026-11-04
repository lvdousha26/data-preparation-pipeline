"""流水线各阶段实现。

每个 stage 的签名统一为::

    stage(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats

这样 ``pipeline.py`` 只需要按顺序串起来，加一级新处理不用改调度逻辑。
"""

from . import (  # noqa: F401
    extract,
    dedup_url,
    dedup_doc,
    dedup_line,
    langid,
    heuristics,
    decontaminate,
    model_filter,
    mix,
    tokenizer,
    pack,
    schedule,
)
