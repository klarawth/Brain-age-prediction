"""Step 7. Fits the stacking ensemble on all training data and writes the test predictions.

With MICE the ensemble is fitted once per imputed dataset and the test predictions are averaged.
The weights the ensemble gives each model are saved to reports/ensemble_weights.csv.
"""

import numpy as np
import pandas as pd

from brain_age.config import FIGURE_DIR, IMPUTATION, OUTPUT_DIR, REPORT_DIR
from brain_age.data import load_imputations, load_train, save_submission
from brain_age.models import ENSEMBLE_MODELS, MODEL_NAMES, build_pipeline
from brain_age.plots import plot_ensemble_weights, set_style


def main():
    datasets = load_imputations(IMPUTATION)
    _, y_train = load_train()

    predictions, weights = [], []
    for k, (X_train, X_test) in enumerate(datasets):
        print(f"Fitting the ensemble on imputed dataset {k + 1} of {len(datasets)}", flush=True)
        pipeline = build_pipeline("stack")
        pipeline.fit(X_train.to_numpy(), y_train.loc[X_train.index].to_numpy())
        predictions.append(pipeline.predict(X_test.to_numpy()))
        weights.append(pipeline.estimator_.final_estimator_.coef_)
        print(f"Flagged {int(pipeline.outlier_mask_.sum())} of {len(X_train)} training subjects as outliers")

    path = OUTPUT_DIR / "submission.csv"
    save_submission(datasets[0][1].index.to_numpy(), np.mean(predictions, axis=0), path)
    print(f"Saved predictions for {len(datasets[0][1])} test subjects to {path}")

    table = pd.DataFrame(
        {"model": list(ENSEMBLE_MODELS), "label": [MODEL_NAMES[k] for k in ENSEMBLE_MODELS],
         "weight": np.mean(weights, axis=0).round(4)}
    )
    table.to_csv(REPORT_DIR / "ensemble_weights.csv", index=False)
    print(table.to_string(index=False))
    set_style()
    plot_ensemble_weights(table, FIGURE_DIR / "ensemble_weights.png")
    print(f"Saved figure to {FIGURE_DIR / 'ensemble_weights.png'}")


if __name__ == "__main__":
    main()
