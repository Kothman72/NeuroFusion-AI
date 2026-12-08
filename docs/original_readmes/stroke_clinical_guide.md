# Project Guide: Learning from a Stroke Dataset

This guide explains the ideas behind the project. It is intended for educational use, not clinical use.

## 1. The question and the data

The project treats stroke prediction as a **supervised binary-classification** task. Each row describes a person using fields such as age, hypertension, heart disease, average glucose level, BMI, work type, and smoking status. The `stroke` column is the label: `1` means a stroke was recorded and `0` means one was not.

The notebook uses a public Kaggle dataset and keeps a local copy at `data/stroke_data.csv`. Its records are historical examples; they are not a representative sample of every population or a substitute for clinical assessment. Dataset associations also do not show that a feature causes a stroke.

## 2. Why class imbalance matters

Only about **1.8%** of rows in this dataset have a positive stroke label. A model that always predicts “no stroke” would therefore be about 98% accurate while failing to identify any positive cases.

That is why the project reports metrics beyond accuracy:

- **Precision:** among the records flagged by the model, how many are positive?
- **Recall (sensitivity):** among positive records, how many did the model flag?
- **F1 score:** a single summary balancing precision and recall.
- **ROC AUC:** how well scores rank positive records above negative ones across thresholds.
- **PR AUC:** how precision and recall trade off across thresholds; useful to inspect when positives are rare.

No single metric describes every use case. In particular, a strong ranking score does not guarantee that predictions are well calibrated or useful in practice.

## 3. Keeping evaluation honest

The notebook first makes a **stratified train/test split**, preserving the positive-label proportion in both subsets. The test set is held aside until the final evaluation.

Within the training set, **stratified cross-validation** trains and evaluates candidate pipelines across several folds. Preprocessing is inside each pipeline, so imputers, encoders, scalers, and other learned transformations are fitted on training folds rather than on validation data. This helps prevent data leakage.

The notebook compares logistic regression with spline features, histogram gradient boosting, and XGBoost, then combines tuned models using **soft voting** (averaging their predicted scores). A model with multiple learners can still inherit limitations and bias from its data; combining models does not make the result clinically validated.

## 4. Features and missing values

The shared function in `stroke_features.py` adds features such as an indicator for missing BMI, a high-glucose flag, and age interactions with hypertension and heart disease. It also maps missing smoking status to an `"unknown"` category. The model pipeline handles the remaining imputation, encoding, and scaling.

The feature engineering is meant to demonstrate ways to represent data for a model. These transformations do not establish that the resulting variables are medically meaningful or appropriate for care decisions.

## 5. Scores and decision thresholds

The model produces a score for each record. A **threshold** turns that score into a yes/no flag. Raising the threshold usually means fewer records are flagged, often with higher precision and lower recall; lowering it generally catches more positives but creates more false alarms.

This project stores two thresholds selected using **out-of-fold predictions from the training set**:

- **Balanced:** chosen to favor an F1 precision/recall compromise.
- **High sensitivity (screening):** chosen to target high recall, accepting more false positives.

The Streamlit app shows the score and which side of the selected threshold it falls on. The labels “balanced” and “screening” describe the notebook's experimental settings, not validated clinical pathways.

## 6. Reading the current test results

The committed metadata reports the following results on one held-out test set:

| Threshold | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Default 0.5 | 0.982 | 0.000 | 0.000 | 0.000 |
| Balanced | 0.950 | 0.089 | 0.191 | 0.122 |
| Screening | 0.817 | 0.068 | 0.720 | 0.124 |

ROC AUC is **0.844** and PR AUC is **0.092** at each threshold because those ranking metrics evaluate the scores, not the chosen yes/no cutoff. The table shows why accuracy can hide missed positive cases and why high recall can come with many false alarms. These are dataset-specific estimates from a single split, not guarantees about new people or other settings.

## 7. From notebook to app

The notebook saves two files in `model/`:

- `stroke_pipeline.joblib` — preprocessing, feature engineering, and the fitted ensemble.
- `model_metadata.json` — input categories, numeric ranges, thresholds, and evaluation results.

The Streamlit app loads these artifacts and asks for the same input fields expected by the pipeline. `stroke_features.py` must remain importable when loading the saved pipeline because the serialized pipeline refers to that module.

## 8. Important limitations

- The dataset may contain sampling, measurement, and representation biases; its results may not generalize to other populations or clinical settings.
- A model score is not a diagnosis, a personal prognosis, or proof of causation.
- The displayed thresholds and metrics have not been prospectively validated, calibrated for clinical use, or reviewed as a medical device.
- A false positive can cause unnecessary concern; a false negative can provide inappropriate reassurance.
- Do not enter identifiable patient information into this demonstration. Do not use its output to make medical decisions.

The project is best used to study data preparation, imbalanced classification, cross-validation, metric selection, threshold trade-offs, and model deployment.
