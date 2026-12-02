# Brain Age Prediction from MRI Features

## Goal

The brain changes as we age. Grey matter volume shrinks and the cortex gets thinner. People do not age at the same rate, though. A brain that looks older than the person's actual age can be an early sign of neurodegenerative disease such as Alzheimer's or Parkinson's.

This project predicts the age of a person from features of a brain MRI scan. The model has to deal with imperfect data. It fills in missing values, detects outliers in the training labels and separates useful features from irrelevant ones before it fits the regression. Performance is measured with the coefficient of determination R².

## Data

The features come from 3D brain MRI scans. A full scan has about 200 x 200 x 200 voxels. The images were processed with FreeSurfer into 832 anatomical features per subject. Examples are cortex volume, hemisphere surface area and white and grey matter volume.

| File | Content |
|---|---|
| `X_train.csv` | 832 features for 1212 training subjects |
| `y_train.csv` | Age of each training subject |
| `X_test.csv` | 832 features for 776 test subjects |
| `sample.csv` | Submission format |

Training ages range from 42 to 97 years with a median of 70.

The data was modified on purpose in three ways.

* **Missing values.** About 7.6 % of all entries are empty.
* **Outliers.** Some subjects in the training set are outliers.
* **Irrelevant features.** Artificial features were added that carry no information about age.

The data comes from the Kaggle competition of the Advanced Machine Learning course at ETH Zurich (autumn 2025). The files belong in `data/raw/`. The original task description is in [`docs/task_description.pdf`](docs/task_description.pdf).

## Approach

The pipeline has four stages. Each stage answers one of the problems in the data.

### 1. Missing values

Missing entries are filled with an iterative imputer. It predicts each feature from all other features with a small Extra Trees model. This repeats for ten rounds so that the filled values can improve each other. The imputer only sees the training features and never the age.

Mean, median and k nearest neighbour imputation serve as simpler baselines for comparison.

### 2. Feature selection

Five steps reduce the 832 features to a compact set.

| Step | Method | Purpose |
|---|---|---|
| Scaling | Robust scaler (median and interquartile range) | Puts all features on one scale without letting outliers distort it |
| Variance filter | Drops features with variance below 0.01 | Removes features that are almost constant |
| Correlation filter | Drops features with a correlation above 0.95 to another feature | Removes redundant features |
| Univariate selection | Keeps the 200 features with the highest F statistic for age | Removes irrelevant features |
| PCA | Appends the first 20 principal components | Adds compact summaries of the shared structure |

The model receives 220 features in the end.

### 3. Outlier handling

A quick gradient boosting model predicts the age of every training subject. Each prediction comes from a model that did not see this subject. The gap between true and predicted age is turned into a robust z score with the median absolute deviation. Subjects with a z score above 3 are flagged as outliers.

Outliers are not removed. Every subject gets the weight 1 / (1 + z²) instead. Clear outliers therefore have almost no influence on the model while borderline cases still count.

### 4. Models

| Model | Type |
|---|---|
| Ridge regression | Linear baseline |
| Random Forest | Bagged decision trees |
| Extra Trees | Randomised decision trees |
| Gradient Boosting | Boosted decision trees |
| Hist Gradient Boosting | Boosted trees on binned features |
| XGBoost | Boosted trees, tuned with Optuna |
| LightGBM | Boosted trees, tuned with Optuna |
| CatBoost | Boosted trees, tuned with Optuna |
| **Stacking ensemble** | **All tree models combined by a ridge meta model** |

The stacking ensemble is the final model. Each tree model predicts the age. A ridge regression then learns how much to trust each of them.

### Evaluation

All models are compared with 5 fold cross validation and the R² score. Feature selection and outlier weighting are fitted inside each fold. The held out fold therefore never influences which features are chosen or how subjects are weighted.
