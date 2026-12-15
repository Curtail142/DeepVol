
import pandas as pd
import pytest

from deepvol.data.loader import load_train


@pytest.mark.parametrize(
    "rows, error_message",
    [
        ([], "empty"),

        ([(0, 100, None)], "null"),

        ([(0, 100, 0.002),
          (0, 100, 0.003)], "Duplicate"),

        ([(0, 100, 0.0)], "positive"),

        ([(0, 100, -0.005)], "positive"),

        ([(0, 100, float("inf"))], "finite"),

        ([(0, 100, "invalid")], "numeric"),

        ([(-1, 100, 0.002)], "non-negative integers"),

        ([(0, 100.5, 0.002)], "non-negative integers"),
    ],
    ids=[
        "empty_dataset",
        "null_target",
        "duplicate_keys",
        "zero_target",
        "negative_target",
        "infinite_target",
        "non_numeric_target",
        "negative_stock_id",
        "fractional_time_id",
    ],
)
def test_invalid_train_data(tmp_path, rows, error_message):

    df = pd.DataFrame(
        rows,
        columns=["stock_id", "time_id", "target"],
    )

    df.to_csv(tmp_path / "train.csv", index=False)

    with pytest.raises(ValueError, match=error_message):
        load_train(tmp_path)
