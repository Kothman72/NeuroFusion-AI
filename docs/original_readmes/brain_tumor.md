# Brain MRI classifier

An educational Streamlit interface for the CNN trained in the
[Kaggle notebook](https://www.kaggle.com/code/kothman72yahoocom/khaled-braintumor-mri-classification/output).
It predicts one of 30 combinations of tumor category and MRI sequence.

**Research and educational use only:** this model is not clinically validated,
is not a medical device, and must not be used for diagnosis or treatment.
The model always selects from its training classes, even for an unrelated image;
its scores are not calibrated probabilities of disease.

## Project flow

1. The notebook reads the Brain Tumor MRI Images dataset, explores its images
   and class distribution, and encodes the folder names with `LabelEncoder`.
2. It creates stratified training, validation, and test splits (70% / 15% / 15%).
3. Images are decoded as three-channel RGB, resized to 224 x 224 pixels, and
   normalized to the 0-1 range.
4. A sequential CNN is trained with early stopping. The checkpoint
   `best_brain_tumor_model.keras` is saved when validation accuracy improves.
   The notebook also evaluates the restored model on the test split and saves
   a separate final model; the app uses the **best checkpoint**, not the final file.
5. On the first analysis, the app downloads that checkpoint from the latest
   Kaggle notebook output (slug and folder set in `kaggle_config.py`) into
   `artifacts/` if it is not already present. It applies the same
   preprocessing, maps scores using the notebook's saved class order, and
   displays the top three predictions.

## Run locally

Use the project virtual environment, or create one with `python -m venv .venv`.
In PowerShell from the project directory:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For automatic model download, generate an API token in
[Kaggle settings](https://www.kaggle.com/settings/api) and place it in the
existing `.env` file (without quotes around the placeholder):

```dotenv
KAGGLE_API_TOKEN=your_kaggle_api_token
```

Replace the placeholder locally; never share the real token. The app reads
`.env` without overwriting existing environment variables. Alternatively, set
`KAGGLE_API_TOKEN` as an environment variable or manually download
`best_brain_tumor_model.keras` from the linked notebook output into the
`artifacts` folder. The model file is loaded locally when present, without contacting Kaggle.
The token's account must have access to the notebook, and the latest saved run
must contain the checkpoint.

The `.env`, Streamlit secrets, model files, and virtual environment are ignored
by Git. If a token was previously exposed or tracked, revoke it on Kaggle and
remove it from Git history as appropriate.

## Deploy on Streamlit Community Cloud

1. Push the project source and `requirements.txt` to a GitHub repository.
2. Create a Streamlit Community Cloud app using that repository and `app.py`
   as the entry point. Select a Python version supported by the dependencies.
3. In the app's advanced settings or secrets management, add:

   ```toml
   KAGGLE_API_TOKEN = "your_kaggle_api_token"
   ```

4. Deploy. The first prediction downloads the checkpoint to the app's local
   filesystem; a restarted or redeployed instance may need to download it again.
   Do not commit the token or `.streamlit/secrets.toml`. Ensure the notebook
   output is accessible to the token account.

Images are uploaded to the server hosting the app for processing. Do not upload
identifiable patient data to a public or unapproved deployment.

## Troubleshooting

- If the checkpoint is missing, verify that the latest Kaggle notebook run
  completed and published `best_brain_tumor_model.keras`.
- If authentication or download fails, verify the token, notebook permissions,
  and network access. The app does not display Kaggle credentials.
- On Windows, an application-control policy may block native TensorFlow,
  pandas, or other Python DLLs. Ask your administrator to allow the required
  libraries or run the app in an approved environment.