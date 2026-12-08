# Cerebral Stroke Risk Prediction

An educational machine-learning project that explores an imbalanced stroke dataset, trains a scikit-learn classification pipeline, and serves its predictions through a Streamlit app.

> **Important:** This is a research and learning prototype, not a medical device. Its estimates are not diagnoses or treatment recommendations. Do not use them to make healthcare decisions; consult a qualified healthcare professional.

## What is included

- [`khaled-clinicaldata-ml-cerebralstroke-prediction.ipynb`](khaled-clinicaldata-ml-cerebralstroke-prediction.ipynb) — data exploration, model training and evaluation, and model export.
- [`app.py`](app.py) — interactive form for exploring predictions from the saved model.
- [`stroke_features.py`](stroke_features.py) — feature engineering shared by training and inference.
- [`data/stroke_data.csv`](data/stroke_data.csv) — the dataset used by the notebook. The notebook can also download the public dataset from [Kaggle](https://www.kaggle.com/datasets/shashwatwork/cerebral-stroke-predictionimbalaced-dataset) if this local copy is absent.
- [`model/`](model) — the trained pipeline and metadata required by the app.
- [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) — an educational walkthrough of the machine-learning ideas behind the project.

## Run the app

Python 3.13 is recommended. From the project folder, create and activate a virtual environment, then install the pinned dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The committed model files let you start the app without training first.

## Explore and train

Open the notebook in VS Code with the Jupyter extension, or another Jupyter environment. Run its cells from top to bottom to explore the dataset, train and evaluate the models, and save updated files in `model/`. The local CSV is used when available; otherwise the notebook attempts to download the dataset using `kagglehub`.

The app and exported model use the `stroke_features` module. Keep that file in the project when loading the saved pipeline.

## Modeling overview

The target (`stroke`) is rare in this dataset, so accuracy alone can be misleading. The notebook uses a stratified holdout set, stratified cross-validation, and precision-recall metrics. Its soft-voting model combines logistic regression with spline features, histogram gradient boosting, and XGBoost. It selects a balanced threshold and a higher-sensitivity screening threshold from out-of-fold training predictions.

On the current held-out test set, the model's ROC AUC is **0.844** and PR AUC is **0.092**. At the balanced threshold, precision is **0.089** and recall is **0.191**; at the screening threshold, precision is **0.068** and recall is **0.720**. These results illustrate the trade-off between finding more positive cases and generating more false alarms. They do not establish clinical usefulness.

For a step-by-step explanation of these choices and their limitations, read [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md).
