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
