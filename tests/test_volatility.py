
import numpy as np
import pandas as pd
import pytest

from deepvol.features.volatility import (
    add_log_returns,
    realized_volatility,
)


@pytest.fixture
def market_data():
    return pd.DataFrame({
        "time_id": [100, 100, 200, 100, 200],
        "seconds_in_bucket": [20, 0, 10, 10, 0],
        "wap": [1.01, 1.00, 0.99, 1.02, 0.98],
    })


def test_grouped_log_returns(market_data):

    result = add_log_returns(market_data)

    expected = [
        np.nan,
        np.log(1.02 / 1.00),
        np.log(1.01 / 1.02),
        np.nan,
        np.log(0.99 / 0.98),
    ]

    np.testing.assert_allclose(
        result["log_return"],
        expected,
        rtol=0,
        atol=1e-10,
        equal_nan=True,
    )

    assert result["time_id"].tolist() == [
        100, 100, 100, 200, 200
    ]

    assert result["seconds_in_bucket"].tolist() == [
        0, 10, 20, 0, 10
    ]


def test_original_data_unchanged(market_data):

    original = market_data.copy(deep=True)

    add_log_returns(market_data)

    pd.testing.assert_frame_equal(
        market_data, original
    )


def test_realized_volatility():

    returns = pd.Series([
        np.nan,
        0.03,
        -0.04,
    ])

    result = realized_volatility(returns)

    assert result == pytest.approx(
        0.05, abs=1e-10, rel=0
    )


@pytest.mark.parametrize(
    "returns",
    [
        [],
        [np.nan],
        [0.0, 0.0],
    ],
    ids=[
        "empty_returns",
        "missing_returns",
        "zero_returns",
    ],
)
def test_zero_realized_volatility(returns):

    result = realized_volatility(
        pd.Series(returns, dtype=float)
    )

    assert result == 0.0



@pytest.mark.parametrize(
    "wap, error_message",
    [
        (0.0, "positive"),
        (-1.0, "positive"),
        (float("inf"), "finite"),
        (np.nan, "finite"),
        ("invalid", "numeric"),
    ],
    ids=[
        "zero_wap",
        "negative_wap",
        "infinite_wap",
        "missing_wap",
        "non_numeric_wap",
    ],
)
def test_invalid_wap(
    market_data, wap, error_message
):

    invalid_data = market_data.assign(wap=wap)

    with pytest.raises(
        ValueError, match=error_message
    ):
        add_log_returns(invalid_data)


def test_missing_wap_column(market_data):

    invalid_data = market_data.drop(
        columns=["wap"]
    )

    with pytest.raises(ValueError, match="wap"):
        add_log_returns(invalid_data)


def test_infinite_log_returns():

    returns = pd.Series([
        0.02,
        float("inf"),
    ])

    with pytest.raises(ValueError, match="finite"):
        realized_volatility(returns)
