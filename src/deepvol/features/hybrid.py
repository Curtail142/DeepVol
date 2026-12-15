
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from deepvol.config import SEQUENCE_LENGTH, NUM_FEATURES

from deepvol.features.dataset import (
    build_training_dataset,
    build_sequence_dataset,
)

from deepvol.features.market import (
    add_market_features,
    MARKET_FEATURES,
)


SUMMARY_FEATURES = [
    "stock_id",
    "wap_mean",
    "wap_std",
    "spread_mean",
    "spread_std",
    "imbalance_mean",
    "imbalance_std",
    "bid_size_mean",
    "ask_size_mean",
    "book_updates",
    "rv_current",
    "spread_mean_last300",
    "imbalance_mean_last300",
    "bid_size_mean_last300",
    "ask_size_mean_last300",
    "book_updates_last300",
    "rv_last300",
    "trade_price_mean",
    "trade_size_sum",
    "trade_size_mean",
    "trade_order_count",
    "trade_count",
    "trade_size_sum_last300",
    "trade_count_last300",
]


HYBRID_FEATURES = SUMMARY_FEATURES + MARKET_FEATURES


@dataclass
class HybridDataset:
    """Container for aligned hybrid model inputs."""

    X_summary: np.ndarray
    X_sequence: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame
    feature_names: tuple[str, ...]


def build_hybrid_dataset(
    data_dir: str | Path,
) -> HybridDataset:
    """Build aligned statistical and temporal inputs."""

    # A. Generate statistical features

    summary = build_training_dataset(data_dir)

    # B. Add cross-stock market context

    summary = add_market_features(summary)

    # C. Generate temporal sequences

    sequences, sequence_metadata = (
        build_sequence_dataset(data_dir)
    )

    # D. Verify alignment

    alignment_columns = [
        "stock_id",
        "time_id",
        "target_rv_next",
    ]

    summary_metadata = summary[
        alignment_columns
    ].reset_index(drop=True)

    sequence_metadata = sequence_metadata[
        alignment_columns
    ].reset_index(drop=True)

    if not summary_metadata.equals(sequence_metadata):
        raise ValueError(
            "Statistical and temporal datasets are misaligned"
        )

    # E. Create model input arrays

    X_summary = summary[HYBRID_FEATURES].to_numpy(
        dtype=np.float32
    )

    y = summary["target_rv_next"].to_numpy(
        dtype=np.float32
    )

    # F. Validate dimensions

    n_samples = len(summary)

    if X_summary.shape != (n_samples, 45):
        raise ValueError("Invalid summary dimensions")

    if sequences.shape != (
        n_samples,
        SEQUENCE_LENGTH,
        NUM_FEATURES,
    ):
        raise ValueError("Invalid sequence dimensions")

    if y.shape != (n_samples,):
        raise ValueError("Invalid target dimensions")

    # G. Validate numerical values

    for array in [X_summary, sequences, y]:

        if not np.isfinite(array).all():
            raise ValueError(
                "Dataset contains non-finite values"
            )

    if (y <= 0).any():
        raise ValueError("Targets must be positive")

    # H. Return the complete dataset object

    return HybridDataset(
        X_summary=X_summary,
        X_sequence=sequences,
        y=y,
        metadata=summary_metadata[
            ["stock_id", "time_id"]
        ].copy(),
        feature_names=tuple(HYBRID_FEATURES),
    )
