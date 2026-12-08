"""Rebuild the epilepsy pipeline under the unified environment's scikit-learn version.

The original ``epilepsy_pipeline.joblib`` was pickled with scikit-learn 1.7.2, whose
HistGradientBoosting internals cannot be unpickled by scikit-learn 1.9.1 (needed by the clinical
stroke model). This script repeats the original notebook exactly - same data, 80/20 stratified
split, seed, preprocessing and the hyperparameters the notebook's grid search selected - and writes
the new artifacts to ``models/epilepsy``. The original files are kept next to them as
``*.sklearn-1.7.2.*`` for reference.

Usage:  python scripts/rebuild_epilepsy_model.py
"""

import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
TARGET = "Target/Epilepsy Type"
TRAIN_PATH = ROOT / "data" / "epilepsy" / "For_Training_EEG_Free_FEATURE_Epilepsy_Dataset.csv.csv"
TEST_PATH = ROOT / "data" / "epilepsy" / "For_Testing_EEG_FREE_FEATURE_Epilepsy_Dataset.csv.csv"
MODEL_DIR = ROOT / "models" / "epilepsy"
MODEL_PATH = MODEL_DIR / "epilepsy_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"
EXPECTED_SHA256 = "4087e7d9ccad544c49e1394743e331660cee283072a795f2d6a8ce7b7f527c80"

# Selected by the original notebook's grid search (3-fold CV macro F1, train/CV gap <= 0.05).
SELECTED = {
    "max_iter": 80,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 50,
    "l2_regularization": 5.0,
    "class_weight": "balanced",
}


def build_pipeline(numeric_columns, categorical_columns) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant", fill_value="missing", keep_empty_features=True
                            ),
                        ),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    classifier = HistGradientBoostingClassifier(random_state=SEED, early_stopping=False, **SELECTED)
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def main() -> None:
    digest = hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        sys.exit("Training CSV differs from the one the original model was trained on.")

    for path in (MODEL_PATH, METADATA_PATH):
        backup = path.with_name(f"{path.stem}.sklearn-1.7.2{path.suffix}")
        if not backup.exists():
            shutil.copy2(path, backup)

    original = json.loads(
        METADATA_PATH.with_name("metadata.sklearn-1.7.2.json").read_text(encoding="utf-8")
    )

    train_data = pd.read_csv(TRAIN_PATH)
    provided_test = pd.read_csv(TEST_PATH)
    X = train_data.drop(columns=TARGET)
    y = train_data[TARGET].astype(str)
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    numeric_columns = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = X_train.select_dtypes(exclude=np.number).columns.tolist()

    pipeline = build_pipeline(numeric_columns, categorical_columns)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = cross_validate(
        pipeline, X_train, y_train, cv=cv, scoring="f1_macro", return_train_score=True
    )
    pipeline.fit(X_train, y_train)

    labels = sorted(y.unique())
    predictions = pipeline.predict(X_holdout)
    report = classification_report(
        y_holdout, predictions, labels=labels, output_dict=True, zero_division=0
    )
    print("Holdout accuracy:", round(accuracy_score(y_holdout, predictions), 4))
    print("Holdout macro F1:", round(f1_score(y_holdout, predictions, average="macro"), 4))

    joblib.dump(pipeline, MODEL_PATH)
    feature_overlap = int(
        provided_test[X.columns].merge(X.drop_duplicates(), how="inner").shape[0]
    )
    metadata = {
        **original,
        "training_csv_sha256": digest,
        "provided_test_feature_overlap_rows": feature_overlap,
        "features": [{"name": c, "dtype": str(X_train[c].dtype)} for c in X_train.columns],
        "classes": labels,
        "train_rows": len(X_train),
        "holdout_rows": len(X_holdout),
        "selected_parameters": {
            "classifier": "HistGradientBoostingClassifier(early_stopping=False, random_state=42)",
            **{f"classifier__{k}": str(v) for k, v in SELECTED.items()},
        },
        "cv_train_macro_f1": float(scores["train_score"].mean()),
        "cv_macro_f1": float(scores["test_score"].mean()),
        "cv_macro_f1_std": float(scores["test_score"].std()),
        "holdout_classification_report": report,
        "holdout_confusion_matrix_labels": labels,
        "holdout_confusion_matrix": confusion_matrix(y_holdout, predictions, labels=labels).tolist(),
        "rebuilt_for_unified_environment": (
            "Refit with the notebook's recipe and selected hyperparameters because the "
            "scikit-learn 1.7.2 pickle cannot be loaded by scikit-learn 1.9.1."
        ),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    reloaded = joblib.load(MODEL_PATH)
    np.testing.assert_array_equal(predictions, reloaded.predict(X_holdout))
    print(f"Saved and verified {MODEL_PATH}")


if __name__ == "__main__":
    main()
