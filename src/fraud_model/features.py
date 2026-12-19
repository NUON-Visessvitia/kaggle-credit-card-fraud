"""Turning raw rows into model inputs."""

import pandas as pd

from .config import ID_COLUMN, TARGET, TEXT_COLUMNS


def get_feature_columns(train: pd.DataFrame) -> list[str]:
    """Every column except the row id and the answer."""
    return [c for c in train.columns if c not in (ID_COLUMN, TARGET)]


def prepare(data: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Pick the feature columns and mark the text ones as categories.

    Categories come from `train`, so train and test are coded the same way.
    """
    features = get_feature_columns(train)
    prepared = data[features].copy()
    for col in TEXT_COLUMNS:
        if col in prepared:
            prepared[col] = pd.Categorical(prepared[col], categories=sorted(train[col].unique()))
    return prepared
