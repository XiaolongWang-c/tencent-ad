"""Lightweight TAAC2026 training framework."""

from .config import ExperimentConfig, load_experiment_config
from .data import DuckDBParquetDataSource
from .trainer import run_experiment

__all__ = [
    "DuckDBParquetDataSource",
    "ExperimentConfig",
    "load_experiment_config",
    "run_experiment",
]
