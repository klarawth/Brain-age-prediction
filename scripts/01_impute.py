"""Step 1. Fills in the missing values and caches the imputed features in data/interim."""

import argparse

from brain_age.config import IMPUTATION
from brain_age.data import load_imputed
from brain_age.preprocessing import IMPUTATION_STRATEGIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=IMPUTATION_STRATEGIES,
        default=[IMPUTATION],
        help="Imputation strategies to run. Step 5 needs all of them.",
    )
    args = parser.parse_args()

    for strategy in args.strategies:
        print(f"Imputing with strategy '{strategy}'")
        X_train, X_test = load_imputed(strategy)
        n_missing = int(X_train.isna().sum().sum() + X_test.isna().sum().sum())
        print(f"Done. {len(X_train)} training and {len(X_test)} test subjects. {n_missing} missing values left.")


if __name__ == "__main__":
    main()
