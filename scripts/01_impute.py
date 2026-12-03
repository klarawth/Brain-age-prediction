"""Step 1. Fills in the missing values and caches the imputed features in data/interim."""

import argparse

from brain_age.config import IMPUTATION
from brain_age.data import load_imputations
from brain_age.preprocessing import IMPUTATION_STRATEGIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=IMPUTATION_STRATEGIES,
        default=[IMPUTATION],
        help="Imputation strategies to run. Step 2 compares all of them.",
    )
    args = parser.parse_args()

    for strategy in args.strategies:
        print(f"Imputing with strategy '{strategy}'")
        datasets = load_imputations(strategy)
        X_train, X_test = datasets[0]
        n_missing = sum(int(tr.isna().sum().sum() + te.isna().sum().sum()) for tr, te in datasets)
        print(
            f"Done. {len(datasets)} imputed dataset(s) with {len(X_train)} training and {len(X_test)} test subjects. "
            f"{n_missing} missing values left."
        )


if __name__ == "__main__":
    main()
