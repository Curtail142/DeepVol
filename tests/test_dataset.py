
import deepvol.features.hybrid as hybrid_module

from deepvol.features.hybrid import (
    HybridDataset,
    build_hybrid_dataset,
    SUMMARY_FEATURES,
    HYBRID_FEATURES,
)

import pandas as pd
import pytest
import numpy as np
from deepvol.features.dataset import (
    build_stock_features,
    build_training_dataset,
    build_sequence_dataset,
)
from deepvol.features.sequence import SEQUENCE_FEATURES

def write_partition(data_dir, dataset, stock_id, df):

    path = data_dir / dataset / f"stock_id={stock_id}"

    path.mkdir(parents=True, exist_ok=True)

    df.to_parquet(
        path / "part-0.parquet",
        index=False,
    )


@pytest.fixture
def optiver_data(tmp_path):

    train = pd.DataFrame({
        "stock_id": [1, 0, 0],
        "time_id": [100, 200, 100],
        "target": [0.005, 0.004, 0.002],
        "row_id": ["1-100", "0-200", "0-100"],
    })

    train.to_csv(
        tmp_path / "train.csv",
        index=False,
    )

    book_0 = pd.DataFrame({
        "time_id": [100, 100, 200],
        "seconds_in_bucket": [0, 300, 0],
        "bid_price1": [0.99, 1.01, 1.99],
        "ask_price1": [1.01, 1.03, 2.01],
        "bid_size1": [100, 200, 300],
        "ask_size1": [100, 200, 300],
    })

    book_1 = pd.DataFrame({
        "time_id": [100, 100],
        "seconds_in_bucket": [0, 300],
        "bid_price1": [2.99, 3.01],
        "ask_price1": [3.01, 3.03],
        "bid_size1": [400, 500],
        "ask_size1": [400, 500],
    })

    trade_0 = pd.DataFrame({
        "time_id": [100, 100],
        "seconds_in_bucket": [10, 310],
        "price": [1.00, 1.02],
        "size": [100, 200],
        "order_count": [1, 2],
    })

    trade_1 = pd.DataFrame({
        "time_id": [100],
        "seconds_in_bucket": [10],
        "price": [3.00],
        "size": [900],
        "order_count": [5],
    })

    write_partition(
        tmp_path, "book_train.parquet", 0, book_0
    )

    write_partition(
        tmp_path, "book_train.parquet", 1, book_1
    )

    write_partition(
        tmp_path, "trade_train.parquet", 0, trade_0
    )

    write_partition(
        tmp_path, "trade_train.parquet", 1, trade_1
    )

    return tmp_path



def test_build_stock_features(optiver_data):

    result = build_stock_features(optiver_data, 0)

    assert result.shape == (2, 25)
    assert result["stock_id"].eq(0).all()
    assert result["time_id"].is_unique

    row = result.set_index("time_id").loc[100]

    assert row["wap_mean"] == pytest.approx(1.01)
    assert row["trade_size_sum"] == 300


def test_training_dataset_shape(optiver_data):

    result = build_training_dataset(optiver_data)

    assert result.shape == (3, 27)

    assert not result.duplicated(
        subset=["stock_id", "time_id"]
    ).any()

    feature_columns = [
        col for col in result.columns
        if col not in [
            "time_id",
            "row_id",
            "target_rv_next",
        ]
    ]

    assert len(feature_columns) == 24


def test_composite_key_matching(optiver_data):

    result = build_training_dataset(optiver_data)

    result = result.set_index(
        ["stock_id", "time_id"]
    )

    stock_0 = result.loc[(0, 100)]
    stock_1 = result.loc[(1, 100)]

    assert stock_0["target_rv_next"] == pytest.approx(
        0.002
    )

    assert stock_1["target_rv_next"] == pytest.approx(
        0.005
    )

    assert stock_0["trade_size_sum"] == 300
    assert stock_1["trade_size_sum"] == 900

    assert stock_0["wap_mean"] == pytest.approx(1.01)
    assert stock_1["wap_mean"] == pytest.approx(3.01)


def test_missing_feature_imputation(optiver_data):

    result = build_training_dataset(optiver_data)

    row = result.set_index(
        ["stock_id", "time_id"]
    ).loc[(0, 200)]

    assert row["trade_size_sum"] == 0
    assert row["trade_count"] == 0
    assert row["wap_std"] == 0
    assert row["book_updates_last300"] == 0

    assert row["target_rv_next"] == pytest.approx(
        0.004
    )

    assert not result.isna().any().any()


def test_missing_training_features(optiver_data):

    train = pd.read_csv(optiver_data / "train.csv")

    extra_row = pd.DataFrame({
        "stock_id": [0],
        "time_id": [999],
        "target": [0.006],
        "row_id": ["0-999"],
    })

    train = pd.concat(
        [train, extra_row],
        ignore_index=True,
    )

    train.to_csv(
        optiver_data / "train.csv",
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="Missing features for training labels",
    ):
        build_training_dataset(optiver_data)


def test_sequence_dataset_shape(optiver_data):

    sequences, metadata = build_sequence_dataset(
        optiver_data
    )

    assert sequences.shape == (3, 60, 8)
    assert sequences.dtype == np.float32

    assert metadata.shape == (3, 3)

    assert np.isfinite(sequences).all()


def test_sequence_metadata_order(optiver_data):

    sequences, metadata = build_sequence_dataset(
        optiver_data
    )

    assert metadata["stock_id"].tolist() == [1, 0, 0]

    assert metadata["time_id"].tolist() == [
        100, 200, 100
    ]

    np.testing.assert_allclose(
        metadata["target_rv_next"],
        [0.005, 0.004, 0.002],
    )


def test_sequence_tensor_alignment(optiver_data):

    sequences, metadata = build_sequence_dataset(
        optiver_data
    )

    wap = SEQUENCE_FEATURES.index("wap")

    expected = [3.00, 2.00, 1.00]

    np.testing.assert_allclose(
        sequences[:, 0, wap],
        expected,
        rtol=0,
        atol=1e-6,
    )


def test_sequence_trade_volume_alignment(optiver_data):

    sequences, metadata = build_sequence_dataset(
        optiver_data
    )

    volume = SEQUENCE_FEATURES.index("trade_volume")

    total_volume = sequences[:, :, volume].sum(axis=1)

    np.testing.assert_allclose(
        total_volume,
        [900, 0, 300],
    )


def test_hybrid_dataset_alignment(optiver_data):

    summary = build_training_dataset(optiver_data)

    sequences, metadata = build_sequence_dataset(
        optiver_data
    )

    columns = [
        "stock_id",
        "time_id",
        "target_rv_next",
    ]

    pd.testing.assert_frame_equal(
        summary[columns].reset_index(drop=True),
        metadata[columns].reset_index(drop=True),
    )

    volume = SEQUENCE_FEATURES.index("trade_volume")

    np.testing.assert_allclose(
        summary["trade_size_sum"],
        sequences[:, :, volume].sum(axis=1),
    )


def test_hybrid_dataset_dimensions(optiver_data):

    dataset = build_hybrid_dataset(optiver_data)

    assert isinstance(dataset, HybridDataset)

    assert dataset.X_summary.shape == (3, 45)
    assert dataset.X_sequence.shape == (3, 60, 8)
    assert dataset.y.shape == (3,)
    assert dataset.metadata.shape == (3, 2)

    assert dataset.X_summary.dtype == np.float32
    assert dataset.X_sequence.dtype == np.float32
    assert dataset.y.dtype == np.float32


def test_hybrid_feature_contract(optiver_data):

    dataset = build_hybrid_dataset(optiver_data)

    assert len(SUMMARY_FEATURES) == 24
    assert len(dataset.feature_names) == 45
    assert len(set(dataset.feature_names)) == 45

    assert dataset.feature_names == tuple(
        HYBRID_FEATURES
    )

    for column in ["target_rv_next", "time_id", "row_id"]:
        assert column not in dataset.feature_names

    assert dataset.feature_names[0] == "stock_id"

    np.testing.assert_allclose(
        dataset.X_summary[:, 0],
        [1, 0, 0],
    )


def test_hybrid_target_alignment(optiver_data):

    dataset = build_hybrid_dataset(optiver_data)

    np.testing.assert_allclose(
        dataset.y,
        [0.005, 0.004, 0.002],
    )

    assert dataset.metadata["stock_id"].tolist() == [
        1, 0, 0
    ]

    assert dataset.metadata["time_id"].tolist() == [
        100, 200, 100
    ]

    np.testing.assert_allclose(
        dataset.X_sequence[:, 0, 0],
        [3.0, 2.0, 1.0],
    )


def test_hybrid_market_context(optiver_data):

    dataset = build_hybrid_dataset(optiver_data)

    column = dataset.feature_names.index(
        "other_stocks_wap_mean_mean"
    )

    np.testing.assert_allclose(
        dataset.X_summary[:, column],
        [1.01, 0.0, 3.01],
        atol=1e-6,
        rtol=0,
    )


def test_hybrid_rejects_misalignment(
    optiver_data, monkeypatch
):

    original_builder = hybrid_module.build_sequence_dataset

    def misaligned_builder(data_dir):

        sequences, metadata = original_builder(data_dir)

        metadata = metadata.iloc[::-1].reset_index(
            drop=True
        )

        return sequences, metadata

    monkeypatch.setattr(
        hybrid_module,
        "build_sequence_dataset",
        misaligned_builder,
    )

    with pytest.raises(ValueError, match="misaligned"):
        build_hybrid_dataset(optiver_data)


def test_hybrid_rejects_nonfinite_values(
    optiver_data, monkeypatch
):

    original_builder = hybrid_module.build_sequence_dataset

    def invalid_builder(data_dir):

        sequences, metadata = original_builder(data_dir)

        sequences[0, 0, 0] = np.inf

        return sequences, metadata

    monkeypatch.setattr(
        hybrid_module,
        "build_sequence_dataset",
        invalid_builder,
    )

    with pytest.raises(ValueError, match="non-finite"):
        build_hybrid_dataset(optiver_data)


def test_hybrid_rejects_invalid_dimensions(
    optiver_data, monkeypatch
):

    original_builder = hybrid_module.build_sequence_dataset

    def invalid_builder(data_dir):

        sequences, metadata = original_builder(data_dir)

        return sequences[:, :-1, :], metadata

    monkeypatch.setattr(
        hybrid_module,
        "build_sequence_dataset",
        invalid_builder,
    )

    with pytest.raises(
        ValueError,
        match="Invalid sequence dimensions",
    ):
        build_hybrid_dataset(optiver_data)
