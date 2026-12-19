"""Loading the competition files."""

from pathlib import Path

import pandas as pd

from .config import DATA_DIR


def load_data(data_dir: Path = DATA_DIR):
    """Return (train, test, sample_submission) DataFrames."""
    data_dir = Path(data_dir)
    missing = [f for f in ("train.csv", "test.csv", "sample_submission.csv")
               if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {data_dir}. See data/README.md for how to download them."
        )
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    return train, test, sample
