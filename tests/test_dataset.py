
import pandas as pd
import pytest

from deepvol.features.dataset import (
    build_stock_features,
    build_training_dataset,
)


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
