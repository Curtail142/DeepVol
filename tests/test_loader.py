
import pandas as pd
import pytest

from deepvol.data.loader import (
    load_train,
    load_book,
    load_trade,
)


def test_load_train_valid(tmp_path):
    df = pd.DataFrame({
        "stock_id": [0, 1],
        "time_id": [100, 100],
        "target": [0.002, 0.003],
    })

    df.to_csv(tmp_path / "train.csv", index=False)

    result = load_train(tmp_path)

    assert len(result) == 2
    pd.testing.assert_frame_equal(result, df)


def test_load_train_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_train(tmp_path)


def test_load_train_missing_columns(tmp_path):
    df = pd.DataFrame({
        "stock_id": [0],
        "time_id": [100],
    })

    df.to_csv(tmp_path / "train.csv", index=False)

    with pytest.raises(ValueError, match="target"):
        load_train(tmp_path)
        
        

@pytest.fixture
def book_data():
    return pd.DataFrame({
        "time_id": [100, 100],
        "seconds_in_bucket": [0, 10],
        "bid_price1": [0.99, 1.00],
        "ask_price1": [1.01, 1.02],
        "bid_size1": [100, 120],
        "ask_size1": [150, 130],
    })


@pytest.fixture
def trade_data():
    return pd.DataFrame({
        "time_id": [100, 100],
        "seconds_in_bucket": [5, 15],
        "price": [1.00, 1.01],
        "size": [200, 300],
        "order_count": [2, 3],
    })
    
    

def write_partition(data_dir, dataset, stock_id, df):

    partition_path = (
        data_dir
        / dataset
        / f"stock_id={stock_id}"
    )

    partition_path.mkdir(parents=True, exist_ok=True)

    df.to_parquet(
        partition_path / "part-0.parquet",
        index=False,
    )


def test_load_book_valid(tmp_path, book_data):

    write_partition(
        tmp_path, "book_train.parquet", 0, book_data
    )

    result = load_book(tmp_path, 0)

    pd.testing.assert_frame_equal(result, book_data)


def test_load_trade_valid(tmp_path, trade_data):

    write_partition(
        tmp_path, "trade_train.parquet", 0, trade_data
    )

    result = load_trade(tmp_path, 0)

    pd.testing.assert_frame_equal(result, trade_data)
    

def test_load_book_missing_partition(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_book(tmp_path, 999)


def test_load_trade_missing_partition(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_trade(tmp_path, 999)


def test_load_book_invalid_schema(tmp_path, book_data):

    invalid_data = book_data.drop(columns=["bid_price1"])

    write_partition(
        tmp_path, "book_train.parquet", 0, invalid_data
    )

    with pytest.raises(ValueError, match="bid_price1"):
        load_book(tmp_path, 0)



def test_stock_partition_isolation(tmp_path, book_data):

    stock_0 = book_data.copy()
    stock_1 = book_data.copy()

    stock_1["bid_size1"] = [500, 600]

    write_partition(
        tmp_path, "book_train.parquet", 0, stock_0
    )

    write_partition(
        tmp_path, "book_train.parquet", 1, stock_1
    )

    result = load_book(tmp_path, 1)

    pd.testing.assert_frame_equal(result, stock_1)




@pytest.mark.parametrize(
    "changes, error_message",
    [
        ({"bid_price1": None}, "null"),

        ({"ask_price1": float("inf")}, "finite"),

        ({"bid_price1": "invalid"}, "numeric"),

        ({"time_id": -1}, "non-negative integers"),

        ({"seconds_in_bucket": 10.5}, "non-negative integers"),

        ({"seconds_in_bucket": 600}, "exceeds window"),

        ({"bid_price1": 0}, "prices must be positive"),

        ({"bid_size1": -100}, "sizes cannot be negative"),

        ({"bid_size1": 0, "ask_size1": 0},
         "Total book size must be positive"),
    ],
    ids=[
        "null_price",
        "infinite_price",
        "non_numeric_price",
        "negative_time_id",
        "fractional_second",
        "invalid_window",
        "zero_price",
        "negative_size",
        "zero_total_size",
    ],
)
def test_invalid_book_data(
    tmp_path, book_data, changes, error_message
):

    invalid_data = book_data.assign(**changes)

    write_partition(
        tmp_path, "book_train.parquet", 0, invalid_data
    )

    with pytest.raises(ValueError, match=error_message):
        load_book(tmp_path, 0)



@pytest.mark.parametrize(
    "changes, error_message",
    [
        ({"price": -1}, "prices must be positive"),

        ({"size": -100}, "size cannot be negative"),

        ({"order_count": -1}, "non-negative integers"),

        ({"order_count": 2.5}, "non-negative integers"),

        ({"seconds_in_bucket": 600}, "exceeds window"),
    ],
    ids=[
        "negative_price",
        "negative_trade_size",
        "negative_order_count",
        "fractional_order_count",
        "invalid_window",
    ],
)
def test_invalid_trade_data(
    tmp_path, trade_data, changes, error_message
):

    invalid_data = trade_data.assign(**changes)

    write_partition(
        tmp_path, "trade_train.parquet", 0, invalid_data
    )

    with pytest.raises(ValueError, match=error_message):
        load_trade(tmp_path, 0)
