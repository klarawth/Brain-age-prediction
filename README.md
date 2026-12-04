# Brain Age Prediction from MRI Features

## Contents

- [Goal](#goal)
  - [The score: coefficient of determination R²](#the-score-coefficient-of-determination-r)
- [Data](#data)
- [Approach](#approach)
  - [1. Missing values](#1-missing-values)
  - [2. Feature selection](#2-feature-selection)
  - [3. Outlier handling](#3-outlier-handling)
  - [4. Models](#4-models)
  - [5. Hyperparameter tuning](#5-hyperparameter-tuning)
  - [Evaluation](#evaluation)
- [How to run](#how-to-run)
- [Results](#results)

## Goal

The brain changes as we age. Grey matter volume shrinks and the cortex gets thinner. People do not age at the same rate, though. A brain that looks older than the person's actual age can be an early sign of neurodegenerative disease such as Alzheimer's or Parkinson's.

This project predicts the age of a person from features of a brain MRI scan. The model has to deal with imperfect data. It fills in missing values, detects outliers in the training labels and separates useful features from irrelevant ones before it fits the regression. Performance is measured with the coefficient of determination R².

### The score: coefficient of determination R²

R² compares the squared errors of the model with the squared errors of the simplest possible guess, which is to predict the mean age for everybody.

$$
R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}
$$

Here $y_i$ is the true age of subject $i$, $\hat{y}_i$ the predicted age and $\bar{y}$ the mean age.

* **Range:** from minus infinity up to 1.
* **R² = 1:** every age is predicted exactly.
* **R² = 0:** the model is no better than always predicting the mean age (about 70 years here).
* **R² below 0:** the model is worse than that.

## Data

The features come from 3D brain MRI scans. A full scan has about 200 x 200 x 200 voxels. The images were processed with FreeSurfer into anatomical features such as cortex volume, hemisphere surface area and white and grey matter volume. Together with the artificial features described below, every subject has 832 features.

| File | Content |
|---|---|
| `X_train.csv` | 832 features for 1212 training subjects |
| `y_train.csv` | Age of each training subject |
| `X_test.csv` | 832 features for 776 test subjects |
| `sample.csv` | Format of the test predictions |

Training ages range from 42 to 97 years with a median of 70.

The data was modified on purpose in three ways before it was handed out.

* **Irrelevant features:** artificial features were added to the FreeSurfer features. They carry no information about age and have to be found and left out.
* **Outliers:** some subjects (whole rows) in the training set are outliers.
* **Missing values:** entries were deleted in the training and the test set. About 7.6 % of all entries are empty.

The slides in this README are excerpts from the task description that came with the data.

<img src="docs/task/slide_16_data_modifications.png" alt="Slide: the data was modified in three ways" width="620">

*Task description, slide 16.*

**Outliers in more detail:** the task description speaks of outlier samples in the training set. Whole subjects (rows) are outliers, not single unusual values within a feature. It does not say how they were made. In this data they show up as subjects whose recorded age does not fit their brain at all, for example a 93 year old whose brain features look like those of a typical 53 year old.

Two checks suggest that these ages were changed on purpose, rather than belonging to unusual but genuine people.

* **Too many and too far off:** if the prediction errors of the final ensemble were normally distributed, about 3 of the 1212 subjects would lie more than three typical errors (about 15 years) away from their prediction. 39 do, and 5 lie more than six typical errors away, up to 42 years.
* **The brains look normal:** a search for unusual feature values (Isolation Forest, local outlier factor, number of extreme values, share of missing values) does not single out these subjects. Only 4 of the 29 flagged subjects are among the 29 most unusual rows.

This cannot be proven without the original data. The subjects with the largest errors are almost certainly altered. For borderline cases, errors of 15 to 20 years at the very young or very old end, a genuine but hard case is also possible.

In this project they are called **label outliers**. The label is the value the model has to predict, here the age. The brain features of these subjects do not stand out, only the age attached to them is implausible. No model can predict such ages, because nothing in the features points to them.

**Why the model should not predict them well:** the outliers were added on purpose, so predicting their recorded age would mean learning the error. The task asks for a model that is robust against them (slide 18 below), one that the outliers do not pull away from the real relation between brain and age. A large error on these subjects is therefore expected, as long as the other subjects are predicted well.

The files belong in `data/raw/`.

## Approach

The pipeline has five parts. The first four each answer one of the problems in the data. The fifth tunes the settings.

### 1. Missing values

<img src="docs/task/slide_17_missing_values.png" alt="Slide: filling missing values" width="620">

*Task description, slide 17.*

Step 2 compares five strategies with the same pipeline and a fixed reference model (Hist Gradient Boosting with default settings). Only the imputation changes. The imputer only sees the training features and never the age.

| Strategy | How a missing value is filled |
|---|---|
| Mean | Mean of the feature |
| Median | Median of the feature |
| k nearest neighbours | Average of the 7 most similar subjects, on standardised features |
| Iterative (Extra Trees) | Predicted from the other features with small tree models, ten rounds, one filled dataset |
| MICE | Multivariate imputation by chained equations ([Azur et al., 2011](https://doi.org/10.1002/mpr.329)), see below |

MICE follows the same round based idea as the iterative imputer, with two differences. First, each feature is predicted with a linear model (Bayesian ridge) from its 100 most correlated features. Second, MICE does not fill in the single most likely value. The linear model also knows how far off its predictions typically are. MICE adds a random deviation of that typical size to each filled value. If the model predicts 5.0 for a missing value and is usually off by about 0.3, the filled value might be 4.8 in one run and 5.3 in the next. The filled values therefore vary as much as real measurements would, instead of all sitting exactly on the prediction. Five runs with different random seeds give five slightly different datasets. The model is trained on each of them and the five predictions are averaged. The spread between the datasets reflects how uncertain the filled values are. Features are standardised before imputation, and filled values are kept inside the observed range of each feature.

| Strategy | R² | R² without label outliers (comparison only) |
|---|---|---|
| **MICE (5 datasets)** | **0.512 ± 0.030** | 0.630 ± 0.018 |
| Median | 0.506 ± 0.042 | 0.612 ± 0.017 |
| Mean | 0.504 ± 0.032 | 0.613 ± 0.016 |
| k nearest neighbours | 0.501 ± 0.027 | 0.613 ± 0.019 |
| Iterative (Extra Trees) | 0.491 ± 0.023 | 0.612 ± 0.020 |

![Imputation strategies](reports/figures/imputation_comparison.png)

The four single imputations end up almost level. MICE scores best, but only by 0.006 to 0.02, which is less than the spread between the folds. The small gain probably comes less from better filled values than from averaging five models trained on slightly different data. All later steps use MICE. Tuning uses only the first of the five datasets to save time, cross validation and the final model use all five.

### 2. Feature selection

<img src="docs/task/slide_19_feature_selection.png" alt="Slide: feature selection" width="620">

*Task description, slide 19.*

The task asks to separate the useful features from irrelevant and redundant ones. Every model runs through the same filters and then picks its own number of features.

| Step | Method | Purpose |
|---|---|---|
| Scaling | Robust scaler (median and interquartile range) | Puts all features on one scale. Extreme values do not distort the scale, but they stay extreme. |
| Variance filter | Drops features with variance below 0.01 | Removes features that are almost constant |
| Correlation filter | Drops features that correlate above a threshold with another feature (tuned) | Removes redundant features |
| Univariate selection | Tests each feature on its own against age and keeps the strongest ones, a separate number per model (tuned) | Removes irrelevant features |
| PCA | Appends the leading principal components (number tuned, zero allowed) | Adds compact summaries of the shared structure |
| Standardisation | Mean 0 and variance 1 | Needed by the kernel and linear models, ignored by the trees |
| Capping (Ridge and Lasso only) | Caps every feature at a number of standard deviations (tuned, including no capping) | Keeps single extreme values from dominating a linear prediction |

**Univariate selection:** univariate means one variable at a time. Every feature is tested on its own for how strongly it is related to age, with an F test. The F test measures how well a straight line through this one feature predicts age, compared with no line at all. The features with the highest F values are kept. The test is fast and easily removes artificial features that carry no information about age. It does not see how features work together, which the models handle afterwards.

Models can differ in how many features they handle well, so each model tunes its own number instead of sharing one. In the end all five chose about 200 features (see tuning).

**Correlation filter:** the filter is tuned, and tuning chose not to filter. In the final pipeline it removes no feature. At a threshold of 0.95 it would remove about 45 of the 828 features, at 0.90 about 60. Removing them did not help. The filter decides which feature of a correlated pair to drop by its position in the table, not by how much it says about age, so it can throw away the more useful one. The redundancy that remains does little harm: the univariate selection keeps only 200 features anyway, PCA summarises correlated features, and Ridge and Lasso spread their weight over correlated features.

Capping is only used for the linear models. A first tuning run, still without capping, showed Ridge and Lasso far behind the other models (R² around 0.37 against 0.53). Their out of fold predictions ranged from 19 to 95 years, although nobody in the training data is younger than 42. A linear model adds up weighted feature values, so a single feature that lies 7 or 8 standard deviations away from the mean moves the prediction by decades. Trees and the RBF kernel of SVR level off far from the training data and are hardly affected. Part of the extreme values may be the perturbations that were added to the data on purpose.

### 3. Outlier handling

<img src="docs/task/slide_18_outlier_detection.png" alt="Slide: outlier detection" width="620">

*Task description, slide 18.*

The task asks for a model that classifies every training subject as outlier or not, and names removing the outliers as a solution. The detection below does the classification: every subject with a robust z score above the threshold is flagged. Removing the flagged subjects is one of the three options compared during tuning.

To find label outliers, every training subject first needs a prediction of its age. A small and fast model is enough for this: gradient boosting (Hist Gradient Boosting) with 100 trees and default settings. The prediction for a subject must come from a model that was trained without this subject. Otherwise the model would partly remember the subject's own age, and even a wrong age would look plausible. The training data is therefore split into 5 parts. The model is trained on 4 parts and predicts the 5th, until every subject has been predicted once. Such a prediction is called an out of fold prediction, and the term is used throughout this README.

The difference between true and predicted age is then turned into a robust z score. It divides the difference by the typical size of the differences, measured with the median absolute deviation, which large outliers cannot inflate. A z score of 3 means the subject is three typical errors away from its prediction.

Three ways to use the score are compared during tuning.

| Mode | What happens |
|---|---|
| weight | Every subject gets the weight 1 / (1 + z²). Clear outliers have almost no influence, borderline cases still count. |
| drop | Subjects with a z score above a threshold (2.5 to 4, tuned) are removed. |
| none | All subjects count equally. |

**Result:** none of the two treatments helped. Over all tuning trials, "none" scored 0.522 on average, "weight" 0.508 and "drop" 0.502, so the final models train on all subjects with equal weight. The detection is still part of the pipeline and the comparison is kept, because it is a finding of its own: the models are robust enough that down-weighting the suspicious subjects removes more useful information than noise.

### 4. Models

The model set covers four different ways of learning. A stacking ensemble profits most from models that make different mistakes, so each kind is represented once.

| Model | Kind | How it learns |
|---|---|---|
| Ridge | Linear, L2 penalty | A weighted sum of the features. The penalty strength is chosen by internal cross validation. |
| Lasso | Linear, L1 penalty | Like Ridge, but sets the weights of unhelpful features to exactly zero. |
| Random Forest | Bagging | Many independent trees on random subsets, averaged. |
| LightGBM | Boosting | Trees built one after another, each correcting the errors of the previous ones. |
| SVR | Kernel model | A smooth function through the data with an RBF kernel, no trees at all. |
| **Stacking ensemble** | | **All five combined by a ridge regression with positive weights.** |

The positive weights keep the ensemble readable. Each weight shows how much the ensemble relies on that model.

![Ensemble weights](reports/figures/ensemble_weights.png)

SVR gets the largest weight (0.46), although LightGBM is the better single model. The two make different mistakes, and the ensemble profits most from combining them. Ridge, Lasso and Random Forest add the rest. The weights sum to 1.12. A sum above one stretches the predictions slightly apart again, which works against the pull towards the mean age that every single model shows.

**Why no neural network:** with 1212 subjects there is too little data for a neural network to learn more than the simpler models. On tabular features like these, boosting and kernel models are usually as good or better, and a network needs many more settings tuned without a clear gain.

### 5. Hyperparameter tuning

Settings are tuned with [Optuna](https://optuna.org) in two stages. Ridge and Lasso are fast, so every combination of their settings is tried. For the other stages Optuna does not try every combination. It learns from the earlier trials which regions look promising (tree structured Parzen estimator) and stops a trial early when it is clearly worse than the median of the earlier trials after the first folds. The default settings are always tried first, so every stage shows the gain over the defaults.

**Stage 1, shared settings (25 trials, tested with LightGBM):** these settings then apply to every model.

| Setting | Values |
|---|---|
| Correlation filter | 0.90, 0.95, 0.98, none |
| PCA components | 0, 10, 20, 40, 60, 80 |
| Outlier handling | weight, drop, none |
| Outlier threshold (drop only) | 2.5, 3.0, 3.5, 4.0 |

**Stage 2, one per model:** each model also tunes its own number of features (50 to 400).

| Model | Trials | Tuned settings (range) | Fixed |
|---|---|---|---|
| LightGBM | 40 | number of trees (100 to 600), learning rate (0.03 to 0.15), leaves per tree (8 to 48), min. subjects per leaf (10 to 60), share of subjects per tree (0.6 to 1), share of features per tree (0.2 to 0.8), L1 and L2 penalty (0.01 to 50), min. gain per split (0 to 1) | depth controlled by the number of leaves |
| Random Forest | 20 | share of features per split (sqrt, 0.1, 0.2, 0.33, 0.5), min. subjects per leaf (1 to 10), max. depth (10, 20, none) | 500 trees |
| SVR | 40 | C (1 to 1000), tolerance band (0.1 to 5 years), kernel reach (0.1 to 10 times the default) | RBF kernel |
| Ridge | 40 | every combination of number of features (50 to 400 in steps of 50) and cap (none, 2, 2.5, 3, 4 standard deviations) | penalty chosen internally |
| Lasso | 40 | as for Ridge | penalty chosen internally |

The number of trees and the learning rate are tuned together. A small learning rate needs many trees, so the ranges were chosen to keep their product in a sensible range. With about 800 features, many of them artificial, and only 1212 subjects, LightGBM gets several brakes against overfitting. The L1 and L2 penalties only shrink the values of single leaves. Against irrelevant features the feature preselection and the share of features per tree matter more, so both are tuned as well.

A first tuning run had its best values at the upper edge for two settings, 40 PCA components and C around 230 for SVR (range up to 300). Both ranges were widened, to 80 components and C up to 1000, and the tuning was run again.

Each trial is scored by 5 fold cross validation. The score is the R² on all held out subjects, label outliers included, the same main score as in the evaluation. Feature selection and outlier detection are fitted inside every fold. The outlier handling of stage 1 only changes how the training subjects are weighted. The held out subjects are always scored in full.

**Caveat:** tuning and evaluation use the same training data. Settings that happened to fit the tuning folds well look slightly better than they are. To soften this, tuning uses a different fold split (seed 7) than the evaluation (seed 42). A fully separate check would need nested cross validation, which would take many hours on a laptop.

![Effect of tuning](reports/figures/tuning_summary.png)

![Shared settings](reports/figures/tuning_shared.png)

![Number of features per model](reports/figures/tuning_n_features.png)

The chosen settings are in [`reports/tuning/best_params.json`](reports/tuning/best_params.json) and every trial is listed in `reports/tuning/<stage>_trials.csv`.

**What tuning found:**

* **Shared settings:** no correlation filter, 40 PCA components and no outlier treatment in training. Together they raise LightGBM from 0.510 to 0.532 on the tuning folds.
* **Number of features:** every model works best with about 200 features, and this is by far the most important setting for LightGBM and Random Forest. With more features the artificial ones creep in, with fewer some real information is lost.
* **Model settings:** beyond the number of features, tuning changed little. LightGBM gained 0.008, SVR 0.004, Random Forest nothing. The defaults were already reasonable, and the remaining differences between trials are mostly within the noise of the folds (about ±0.03).
* **Linear models:** capping is the one setting that made a large difference: Ridge from 0.37 to 0.49 and Lasso from 0.37 to 0.50, both with a cap at 2 standard deviations.

### Evaluation

All models are compared with 5 fold cross validation and the R² score. Feature selection and outlier handling are fitted inside each fold. The held out fold therefore never influences which features are chosen or how subjects are weighted.

The main score is the R² on all held out subjects, label outliers included. Every choice in this project, from the imputation over the tuned settings to the model ranking, is based on this score.

**Why the score is not higher:** the training data contains outliers that were added on purpose (slides 16 and 18, see Data). No model can predict them, and a few of them cause a large part of the error. To show how much, every result is also reported without the label outliers. This second number shows how well the model does on subjects that were not altered. It is never used to choose anything. The main score keeps all subjects, because it is not certain which subjects exactly are the altered ones.

Both numbers come from the same out of fold predictions. Only the set of scored subjects changes. The label outliers for this comparison were flagged once and are kept fixed in [`reports/label_outliers.csv`](reports/label_outliers.csv). A subject was flagged if its age is far from the median out of fold prediction of several tree models (robust z score above 3), computed once before tuning.

The comparison has a limit. The outliers are found by their large prediction errors, so leaving them out raises the score partly by construction. If the errors were normally distributed, a z score above 3 would flag about 0.3 % of the subjects, which is around 4 subjects. The list holds 29 subjects (2.4 %), so most of them are very likely the outliers added to the data. Some very young or very old subjects that the model simply predicts badly may still be among them.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .

python scripts/01_impute.py --strategies mean median knn iterative mice   # fill in missing values
python scripts/02_compare_imputation.py                                    # compare imputation strategies
python scripts/03_tune.py all                                              # tune shared settings and models
python scripts/04_cross_validate.py                                        # cross validate all models
python scripts/05_plot_results.py                                          # results and figures
python scripts/06_plot_feature_selection.py                                # feature selection figure
python scripts/07_train_final.py                                           # final model and test predictions
```

The raw data files belong in `data/raw/`. The imputation is set in `src/brain_age/config.py`. Steps 1, 2, 3 and 4 store their results and skip work that is already done. Step 3 can run one stage at a time (`python scripts/03_tune.py shared`, then `lgbm`, `rf`, `svr`, `ridge`, `lasso`) and continues an interrupted stage where it stopped. Step 4 reruns a model automatically when its settings changed.

## Results

All numbers come from step 4: 5 fold cross validation on a different fold split than the tuning, with every model trained on each of the five MICE datasets and the predictions averaged.

| Model | R² | MAE (years) | RMSE (years) | R² without label outliers (comparison only) |
|---|---|---|---|---|
| **Stacking ensemble** | **0.567 ± 0.034** | **4.57** | **6.38** | 0.673 |
| LightGBM | 0.556 ± 0.033 | 4.72 | 6.46 | 0.653 |
| SVR | 0.545 ± 0.025 | 4.65 | 6.54 | 0.644 |
| Random Forest | 0.509 ± 0.025 | 5.06 | 6.80 | 0.600 |
| Lasso | 0.503 ± 0.053 | 5.02 | 6.83 | 0.603 |
| Ridge | 0.501 ± 0.057 | 5.08 | 6.85 | 0.596 |

Mean and standard deviation over the 5 held out folds. The full table is in [`reports/cv_results.csv`](reports/cv_results.csv).

<p>
  <img src="reports/figures/model_comparison.png" alt="Model comparison" width="57%">
  <img src="reports/figures/predicted_vs_true.png" alt="Predicted vs true age" width="41%">
</p>

**Main findings:**

* The **stacking ensemble** is the best model with an R² of 0.567. It is 0.011 above LightGBM, the best single model. Half of the subjects are predicted within 3.4 years of their age, the mean error is 4.6 years.
* The scores are higher than on the tuning folds (LightGBM 0.556 against 0.540), although the fold split changed. Most of the gain comes from averaging over the five MICE datasets, which the tuning did not do to save time.
* The ranking of the models is the same with and without the label outliers.
* The **29 label outliers** (2.4 % of the subjects) cause 32 % of the squared error of the ensemble. Without them its R² would be 0.673. A large part of the remaining error therefore comes from a few subjects whose recorded age cannot be right. This is what the task intends: the outliers were added on purpose, and a robust model should not follow them.

The ensemble pulls its predictions towards the average age of about 70. Its predictions range from 51 to 87 years, while the true ages range from 42 to 97. Young subjects are predicted too old and old subjects too young. This is typical for brain age models when the prediction is uncertain, and it is strongest at the edges where there are few training subjects. The largest errors at the oldest ages also include several of the label outliers, the orange points in the right figure above.
