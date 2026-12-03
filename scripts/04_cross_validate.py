"""Step 4. Cross validates the models and stores their out of fold predictions in outputs/cv.

The models use the tuned settings from step 3 (or the defaults if a stage has not been tuned).
With MICE every model is cross validated on each imputed dataset with the same folds, and the
predictions are averaged.

A model is skipped if its stored predictions were made with exactly the same settings. When a
setting changes, for example after tuning, the model runs again automatically. --force recomputes
in any case.
"""

import argparse
import time

from brain_age.config import IMPUTATION, MICE_N_IMPUTATIONS, MICE_N_NEAREST_FEATURES
from brain_age.data import cv_is_current, fingerprint, load_imputations, load_train, save_cv_predictions
from brain_age.evaluation import cross_validate_datasets, fold_scores
from brain_age.models import MODEL_NAMES, all_models


def main():
    models = all_models()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(models), default=list(models), help="Models to run.")
    parser.add_argument("--force", action="store_true", help="Recompute even if the settings did not change.")
    args = parser.parse_args()

    datasets = load_imputations(IMPUTATION)
    _, y_train = load_train()
    ids = datasets[0][0].index
    X_list = [X_train.to_numpy() for X_train, _ in datasets]
    y = y_train.loc[ids].to_numpy()
    print(f"Imputation '{IMPUTATION}' with {len(X_list)} dataset(s)")

    for key in args.models:
        run_fingerprint = fingerprint(models[key], IMPUTATION, MICE_N_IMPUTATIONS, MICE_N_NEAREST_FEATURES)
        if cv_is_current(key, run_fingerprint) and not args.force:
            print(f"{MODEL_NAMES[key]}: unchanged settings, skipping")
            continue

        started = time.time()
        print(f"{MODEL_NAMES[key]}: running 5 fold CV", flush=True)
        oof, folds = cross_validate_datasets(models[key], X_list, y, label=MODEL_NAMES[key])
        save_cv_predictions(key, ids.to_numpy(), y, oof, folds, run_fingerprint)
        scores = fold_scores(y, oof, folds)
        print(
            f"{MODEL_NAMES[key]}: R2 = {scores.mean():.4f} (std {scores.std():.4f}), "
            f"{(time.time() - started) / 60:.1f} min"
        )


if __name__ == "__main__":
    main()
