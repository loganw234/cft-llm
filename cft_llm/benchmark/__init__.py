"""Frozen held-out benchmark suites (`benchmark_v1`: 30 tasks, `benchmark_v2`: 90 tasks)."""

from .reference_solutions import REFERENCE_SOLUTIONS
from .reference_solutions_v2 import REFERENCE_SOLUTIONS_V2
from .suite import BenchmarkTask, build_benchmark, load_heldout_hashes
from .suite_v2 import build_benchmark_v2, build_benchmark_v2_new, load_heldout_hashes_v2

__all__ = [
    "BenchmarkTask",
    "REFERENCE_SOLUTIONS",
    "REFERENCE_SOLUTIONS_V2",
    "build_benchmark",
    "build_benchmark_v2",
    "build_benchmark_v2_new",
    "load_heldout_hashes",
    "load_heldout_hashes_v2",
]
