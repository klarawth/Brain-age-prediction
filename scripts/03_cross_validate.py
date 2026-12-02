"""Step 3. Cross validates the models and stores their out of fold predictions in outputs/cv.

Models that already have stored predictions are skipped unless --force is set.
"""

import argparse

from brain_age.config import CV_DIR, IMPUTATION
from brain_age.data import load_imputed, load_train, save_cv_predictions
from brain_age.evaluation import cross_validate, fold_scores
from brain_age.models import MODEL_NAMES, all_models, build_pipeline


def main():
    models = all_models()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(models), default=list(models), help="Models to run.")
    parser.add_argument("--force", action="store_true", help="Recompute models that were already run.")
    args = parser.parse_args()

    X_train, _ = load_imputed(IMPUTATION)
    _, y_train = load_train()
    X, y = X_train.to_numpy(), y_train.to_numpy()

    for key in args.models:
        if (CV_DIR / f"{key}.csv").exists() and not args.force:
            print(f"{MODEL_NAMES[key]}: already done, skipping")
            continue

        print(f"{MODEL_NAMES[key]}: running 5 fold CV")
        oof, folds = cross_validate(build_pipeline(models[key]), X, y)
        save_cv_predictions(key, X_train.index.to_numpy(), y, oof, folds)
        scores = fold_scores(y, oof, folds)
        print(f"{MODEL_NAMES[key]}: R2 = {scores.mean():.4f} (std {scores.std():.4f})")


if __name__ == "__main__":
    main()
