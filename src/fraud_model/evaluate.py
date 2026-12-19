"""Scoring and submission checks."""

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def score(y_true, probs) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
    }


def compare(y_val, old_probs, new_probs) -> pd.DataFrame:
    old, new = score(y_val, old_probs), score(y_val, new_probs)
    table = pd.DataFrame(
        {"Old model (11 columns)": old.values(), "New model (all columns)": new.values()},
        index=["ROC-AUC", "PR-AUC"],
    )
    table["Improvement"] = (table.iloc[:, 1] - table.iloc[:, 0]).round(4)
    return table


def check_submission(submission: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Fail loudly if the file doesn't match the competition format."""
    assert submission.shape == sample.shape, "Submission shape differs from sample"
    assert (submission["id"].values == sample["id"].values).all(), "ids differ from sample"
    assert submission.iloc[:, 1].between(0, 1).all(), "Probabilities outside [0, 1]"
