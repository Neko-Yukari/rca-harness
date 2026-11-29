"""Benchmark adapters mapping OpenRCA, RCAEval, and OpenRCA 2.0 to one unified interface."""

from rca_eval.adapters.base import (
    BaseBenchmarkAdapter,
    InMemoryAdapter,
    stratified_split_cases,
)
from rca_eval.adapters.openrca2_adapter import OpenRCA2Adapter
from rca_eval.adapters.openrca_adapter import OpenRCAAdapter
from rca_eval.adapters.rcaeval_adapter import RCAEvalAdapter

__all__ = [
    "BaseBenchmarkAdapter",
    "InMemoryAdapter",
    "OpenRCAAdapter",
    "RCAEvalAdapter",
    "OpenRCA2Adapter",
    "stratified_split_cases",
]
