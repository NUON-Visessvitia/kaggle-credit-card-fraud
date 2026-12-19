"""Run the full pipeline: compare models, retrain, write the submission.

Usage:
    python scripts/train.py
    python scripts/train.py --data-dir path/to/csvs --skip-baseline
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_model import config, evaluate, model, plots  # noqa: E402
from fraud_model.data import load_data  # noqa: E402
from fraud_model.features import get_feature_columns, prepare  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--skip-baseline", action="store_true", help="Don't train the old 11-column model")
    args = parser.parse_args()

    out = args.output_dir
    (out / "figures").mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    train, test, sample = load_data(args.data_dir)
    y = train[config.TARGET]
    print(f"  train {len(train):,} rows | test {len(test):,} rows | fraud rate {y.mean():.2%}")

    X = prepare(train, train)
    X_test = prepare(test, train)
    features = get_feature_columns(train)
    train_idx, val_idx, fit_idx, stop_idx = model.split_indices(y)

    print("Training new model with early stopping...")
    new = model.train_with_early_stopping(X.loc[fit_idx], y.loc[fit_idx], X.loc[stop_idx], y.loc[stop_idx])
    n_trees = new.best_iteration + 1
    new_probs = model.predict_proba(new, X.loc[val_idx])
    metrics = {"best_n_trees": n_trees, "new_model": evaluate.score(y.loc[val_idx], new_probs)}
    print(f"  best trees: {n_trees} | validation {metrics['new_model']}")

    if not args.skip_baseline:
        print("Training old 11-column baseline...")
        old = model.train_old_model(train.loc[train_idx], y.loc[train_idx])
        old_probs = model.predict_proba(old, train.loc[val_idx, config.OLD_FEATURES])
        metrics["old_model"] = evaluate.score(y.loc[val_idx], old_probs)
        print(evaluate.compare(y.loc[val_idx], old_probs, new_probs).to_string())

    print("Retraining on all rows and writing submission...")
    final = model.train_final_model(X, y, n_trees)
    submission = test[[config.ID_COLUMN]].copy()
    submission[config.TARGET] = model.predict_proba(final, X_test)
    evaluate.check_submission(submission, sample)
    submission.to_csv(out / "submission.csv", index=False)
    final.save_model(out / "model.json")

    plots.plot_fraud_rates(train, out / "figures" / "fraud_rate_by_category.png", config.TARGET)
    plots.plot_importance(final, features, out / "figures" / "feature_importance.png")
    metrics["mean_predicted_fraud_rate"] = round(float(submission[config.TARGET].mean()), 4)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Done. Files written to {out}/")


if __name__ == "__main__":
    main()
