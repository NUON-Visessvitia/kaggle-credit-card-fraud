import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_model.evaluate import check_submission  # noqa: E402
from fraud_model.features import get_feature_columns, prepare  # noqa: E402


def _train():
    return pd.DataFrame({
        "id": [0, 1, 2],
        "amount_usd": [10.0, 20.0, 30.0],
        "auth_method": ["PIN", "Biometric", "PIN"],
        "device_type": ["Mobile", "Desktop", "Mobile"],
        "is_fraud": [0, 1, 0],
    })


def test_feature_columns_drop_id_and_target():
    assert get_feature_columns(_train()) == ["amount_usd", "auth_method", "device_type"]


def test_prepare_uses_train_categories_for_test():
    train = _train()
    test = pd.DataFrame({"id": [3], "amount_usd": [5.0], "auth_method": ["PIN"], "device_type": ["Desktop"]})
    a, b = prepare(train, train), prepare(test, train)
    assert str(a["auth_method"].dtype) == "category"
    assert list(a["auth_method"].cat.categories) == list(b["auth_method"].cat.categories)
    assert "id" not in b and "is_fraud" not in b


def test_check_submission_rejects_bad_probabilities():
    sample = pd.DataFrame({"id": [1, 2], "is_fraud": [0.5, 0.5]})
    bad = pd.DataFrame({"id": [1, 2], "is_fraud": [0.1, 1.5]})
    with pytest.raises(AssertionError):
        check_submission(bad, sample)
