
from deepvol.config import (
    WINDOW_SECONDS,
    BIN_SECONDS,
    SEQUENCE_LENGTH,
    RANDOM_SEED,
    TEST_SIZE,
)


def test_sequence_length():
    assert SEQUENCE_LENGTH == 60


def test_window_divisibility():
    assert WINDOW_SECONDS % BIN_SECONDS == 0


def test_random_seed():
    assert RANDOM_SEED == 4337


def test_validation_size():
    assert 0 < TEST_SIZE < 1
