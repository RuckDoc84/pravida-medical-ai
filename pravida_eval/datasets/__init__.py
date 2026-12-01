"""Dataset adapters. Normalized layout under <benchmark_dir>/normalized/:
<variant>.<split>.items.jsonl    inference-visible fields only (NO gold, NO long answer)
<variant>.<split>.answers.jsonl  gold labels, read only by the scorer
"""

from .loader import BENCHMARKS, load_answers, load_items  # noqa: F401
