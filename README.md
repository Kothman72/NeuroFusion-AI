# NeuroFusion AI

**Integrated Multimodal Machine Learning and Deep Learning Framework for Multi-Neurological Disease Detection and Classification**

> Research and education only. None of the models is a medical device or clinically validated.

One Streamlit application, one shared Python virtual environment, five integrated subsystems.

| Subsystem | Condition | Modality | Model | Page |
| --- | --- | --- | --- | --- |
| Epilepsy Type Classifier | Epilepsy (5 classes) | 33 clinical / seizure features | scikit-learn pipeline (HistGradientBoosting) | `/epilepsy` |
| Clinical Stroke Risk Predictor | Cerebral stroke risk | 10 clinical features | Soft-voting ensemble: spline logistic regression + HistGradientBoosting + XGBoost | `/stroke-clinical` |
| Alzheimer's MRI Classifier | Dementia stage (4 classes) | Brain MRI 128x128 | Keras CNN | `/alzheimer` |
| Brain Tumor MRI Classifier | 10 tumor types x 3 MRI sequences (30 classes) | Brain MRI 224x224 | Keras CNN | `/brain-tumor` |
| Brain CT Stroke Classifier | Bleeding / ischemia / normal | Brain CT 128x128 grayscale | Keras CNN | `/stroke-ct` |

Besides the five original apps (all features kept: forms, probability charts, thresholds / decision modes, top-3 scores, Alzheimer
metrics and TXT/JSON export, CT preprocessing preview, Kaggle model download fallback), the app adds:

* **Multimodal Assessment** - run any combination of the models on one case and download a combined JSON / TXT report. It lists the
  independent model outputs side by side (late fusion); it is not a jointly trained diagnostic model.
* **System & Models** - environment versions, model inventory, a one-click end-to-end self-check, recorded model performance.

## Quick start (Windows PowerShell)

```powershell
.\setup_env.ps1        # creates the single .venv, installs everything, runs the self-check
.\run_app.ps1          # or run_app.bat  ->  http://localhost:8501
```

`.\setup_env.ps1 -Locked` installs the exact versions in `requirements.lock.txt`. Requires 64-bit Python 3.13
(on Windows ARM64 use the x64 build, because TensorFlow has no native ARM64 wheel).

Checks: `.\.venv\Scripts\python.exe -m neurofusion.selfcheck` and `.\.venv\Scripts\python.exe -m pytest`.

## Layout

```text
app.py                  entry point (st.navigation)
neurofusion/
  subsystems/           one module per subsystem: INFO + load/predict engine + Streamlit page
  pages/                Home, Multimodal Assessment, System & Models
  kaggle_models.py      shared "download model from Kaggle notebook output" fallback
  selfcheck.py          loads every model and predicts once
models/<subsystem>/     trained models and metadata
data/                   epilepsy and stroke CSV datasets
notebooks/              training notebook of every subsystem (run them in the same .venv)
docs/original_readmes/  READMEs of the original projects
scripts/rebuild_epilepsy_model.py
tests/
```

## One environment: how the conflicts were resolved

The five projects each had their own `.venv` with conflicting pins. Final versions (see `requirements.lock.txt`):

| Package | Original pins | Unified |
| --- | --- | --- |
| scikit-learn | 1.7.2 (epilepsy) / 1.9.1 (others) | **1.9.1** |
| numpy | 2.2.6 / 2.5.5 | **2.5.5** (works with TensorFlow 2.22) |
| pandas | 2.3.3 / 3.1.2 | **3.1.2** |
| streamlit | >=1.57 / >=1.67 / 1.68.0 | **1.68.0** |
| tensorflow / keras | >=2.16 / >=2.20 / 2.22 | **2.22.0 / 3.16** |
| kaggle | >=1.6 / >=2.0 / >=2.2.5 | **2.2.5** |

**Epilepsy model rebuilt.** The saved epilepsy pipeline (pickled with scikit-learn 1.7.2) cannot be loaded by scikit-learn 1.9.1
(`No module named '_loss'`), while the clinical stroke pipeline needs 1.9.1. `scripts/rebuild_epilepsy_model.py` refits the pipeline with the
original notebook's exact recipe (same data, split, seed, preprocessing and selected hyperparameters). Holdout accuracy 0.914 vs 0.915
before; CV macro F1 0.870 vs 0.869. The original files are kept as `models/epilepsy/*.sklearn-1.7.2.*`.

## Notes

* Models are bundled in `models/`. If one is missing, the app downloads it from the Kaggle notebook output; put `KAGGLE_API_TOKEN`
  (or `KAGGLE_USERNAME` + `KAGGLE_KEY`) in `.env` (see `.env.example`). Credentials from the original projects were deliberately not copied.
* The original project folders on the Desktop were left untouched.
