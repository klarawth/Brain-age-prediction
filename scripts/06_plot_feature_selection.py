"""Step 6. Shows how many features remain after each shared filter and how many each model selects."""

from brain_age.config import FIGURE_DIR, IMPUTATION
from brain_age.data import load_imputations, load_train
from brain_age.models import ENSEMBLE_MODELS, MODEL_NAMES, model_pipeline
from brain_age.plots import plot_feature_funnel, set_style


def main():
    X_train, _ = load_imputations(IMPUTATION, limit=1)[0]
    _, y_train = load_train()
    X, y = X_train.to_numpy(), y_train.loc[X_train.index].to_numpy()

    shared_steps, per_model = None, {}
    for key in ENSEMBLE_MODELS:
        pipeline = model_pipeline(key)
        pipeline._fit_features(X, y)
        funnel = pipeline.feature_funnel(X.shape[1])
        if shared_steps is None:
            shared_steps = {k: funnel[k] for k in ("Raw features", "Variance filter", "Correlation filter")}
        per_model[MODEL_NAMES[key]] = funnel["Univariate selection"]

    for step, count in {**shared_steps, **{f"Selected for {k}": v for k, v in per_model.items()}}.items():
        print(f"{step:<28} {count:>4}")
    print(f"Plus {pipeline.pca_.n_components_} PCA components for every model")

    set_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_feature_funnel(shared_steps, per_model, FIGURE_DIR / "feature_selection.png")
    print(f"Saved figure to {FIGURE_DIR / 'feature_selection.png'}")


if __name__ == "__main__":
    main()
