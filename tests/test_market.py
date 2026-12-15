
import numpy as np
import pandas as pd
import pytest

from deepvol.features.market import (
    add_market_features,
    MARKET_SOURCE_FEATURES,
    MARKET_FEATURES,
)


@pytest.fixture
def market_data():

    df = pd.DataFrame({
        "stock_id": [2, 0, 0, 1],
        "time_id": [100, 100, 200, 100],
        "target_rv_next": [0.005, 0.002, 0.009, 0.004],
    }, index=[30, 10, 40, 20])

    for i, feature in enumerate(MARKET_SOURCE_FEATURES):

        df[feature] = (
            np.array([0.06, 0.02, 0.09, 0.04])
            * (i + 1)
        )

    return df


def test_market_feature_shape(market_data):

    result = add_market_features(market_data)

    assert len(MARKET_FEATURES) == 21

    assert result.shape == (
        len(market_data),
        market_data.shape[1] + 21,
    )

    assert result.index.equals(market_data.index)

    assert set(MARKET_FEATURES).issubset(
        result.columns
    )


def test_all_market_feature_means(market_data):

    result = add_market_features(market_data)

    for i, feature in enumerate(MARKET_FEATURES):

        expected = (
            np.array([0.03, 0.05, 0.0, 0.04])
            * (i + 1)
        )

        np.testing.assert_allclose(
            result[feature],
            expected,
            rtol=0,
            atol=1e-10,
        )


def test_single_stock_period(market_data):

    result = add_market_features(market_data)

    row = result.loc[40, MARKET_FEATURES]

    assert (row == 0).all()


def test_market_missing_value_imputation(market_data):

    market_data.loc[10, "rv_current"] = np.nan

    result = add_market_features(market_data)

    expected = [0.02, 0.05, 0.0, 0.03]

    np.testing.assert_allclose(
        result["other_stocks_rv_current_mean"],
        expected,
        rtol=0,
        atol=1e-10,
    )

    assert result.loc[10, "rv_current"] == 0


def test_market_target_independence(market_data):

    original = add_market_features(market_data)

    modified = market_data.assign(
        target_rv_next=999.0
    )

    result = add_market_features(modified)

    pd.testing.assert_frame_equal(
        original[MARKET_FEATURES],
        result[MARKET_FEATURES],
    )

    without_target = add_market_features(
        market_data.drop(columns=["target_rv_next"])
    )

    pd.testing.assert_frame_equal(
        original[MARKET_FEATURES],
        without_target[MARKET_FEATURES],
    )


def test_market_original_data_unchanged(market_data):

    original = market_data.copy(deep=True)

    add_market_features(market_data)

    pd.testing.assert_frame_equal(
        market_data, original
    )


def test_market_duplicate_keys(market_data):

    invalid_data = pd.concat(
        [market_data, market_data.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        add_market_features(invalid_data)


def test_market_missing_columns(market_data):

    invalid_data = market_data.drop(
        columns=["rv_current"]
    )

    with pytest.raises(ValueError, match="rv_current"):
        add_market_features(invalid_data)


def test_market_null_keys(market_data):

    invalid_data = market_data.assign(
        time_id=np.nan
    )

    with pytest.raises(ValueError, match="null"):
        add_market_features(invalid_data)


def test_market_infinite_values(market_data):

    invalid_data = market_data.assign(
        rv_current=float("inf")
    )

    with pytest.raises(ValueError, match="finite"):
        add_market_features(invalid_data)
