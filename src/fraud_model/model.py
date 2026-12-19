"""Splitting, training and predicting."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from . import config


def split_indices(y: pd.Series):
    """Return (train_index, val_index, fit_index, stop_index).

    fit 64% / stop 16% / validation 20%, the same split as the notebook.
    """
    train_index, val_index = train_test_split(
        y.index, test_size=config.VAL_SIZE, random_state=config.RANDOM_STATE
    )
    fit_index, stop_index = train_test_split(
        train_index, test_size=config.STOP_SIZE, random_state=7, stratify=y.loc[train_index]
    )
    return train_index, val_index, fit_index, stop_index


def train_old_model(X: pd.DataFrame, y: pd.Series) -> XGBClassifier:
    """The original 11-column baseline."""
    imbalance = (y == 0).sum() / (y == 1).sum()
    model = XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=np.sqrt(imbalance),
        eval_metric="aucpr", random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    return model.fit(X[config.OLD_FEATURES], y)


def train_with_early_stopping(X_fit, y_fit, X_stop, y_stop) -> XGBClassifier:
    """Add trees until the AUC on the stop set stops improving."""
    model = XGBClassifier(
        n_estimators=config.MAX_TREES,
        early_stopping_rounds=config.EARLY_STOPPING_ROUNDS,
        eval_metric="auc",
        **config.NEW_MODEL_PARAMS,
    )
    return model.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)


def train_final_model(X: pd.DataFrame, y: pd.Series, n_trees: int) -> XGBClassifier:
    """Retrain on every training row with the tree count early stopping found."""
    model = XGBClassifier(n_estimators=n_trees, **config.NEW_MODEL_PARAMS)
    return model.fit(X, y)


def predict_proba(model: XGBClassifier, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
