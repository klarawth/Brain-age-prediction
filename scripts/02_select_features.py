"""Step 2. Shows how many features remain after each selection step."""

from sklearn.pipeline import Pipeline

from brain_age.config import FIGURE_DIR, IMPUTATION
from brain_age.data import load_imputed, load_train
from brain_age.features import feature_funnel, feature_steps
from brain_age.plots import plot_feature_funnel, set_style


def main():
    X_train, _ = load_imputed(IMPUTATION)
    _, y_train = load_train()

    pipeline = Pipeline(feature_steps()).fit(X_train.to_numpy(), y_train.to_numpy())
    funnel = feature_funnel(pipeline, X_train.shape[1])
    for step, count in funnel.items():
        print(f"{step:<22} {count:>4}")

    set_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_feature_funnel(funnel, FIGURE_DIR / "feature_selection.png")
    print(f"Saved figure to {FIGURE_DIR / 'feature_selection.png'}")


if __name__ == "__main__":
    main()
