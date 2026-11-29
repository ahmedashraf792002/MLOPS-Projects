# Liver disease prediction with CML

> Predicting liver disease from patient data, with the experiment set up for DVC data/model versioning and CML reports.

## Overview

`main.py` trains and evaluates a binary classifier that predicts a liver-disease diagnosis from patient features (`Liver_disease_data.csv`, target column `Diagnosis`). It is written as a script, not a notebook, so it can run inside a CI pipeline (GitHub Actions with CML) and write its results to files.

## Goal

Show a reproducible ML experiment: the same script runs locally or in CI, data and models are versioned with DVC, and the evaluation report and plots are produced automatically.

## Data

`data/Liver_disease_data.csv` (not stored in this folder; it is tracked with DVC and kept on a Google Drive remote). Features are scaled with `MinMaxScaler`; the split is 80% train and 20% test with `random_state=42`.

## Approach

- Correlation of every feature with `Diagnosis`, saved as `Correlation.png`.
- Balanced class weights computed with scikit-learn.
- An `XGBClassifier` trained with and without class weights (the script also imports Random Forest and LightGBM).
- For each model: training and test accuracy, precision, recall and F1 are written to `metrics.txt`, with a confusion matrix and ROC curve saved as PNG files.

## Tech stack

Python, scikit-learn, XGBoost, LightGBM, Pandas, Matplotlib, Seaborn, DVC (with `dvc-gdrive`), CML

## Files

- `main.py`: training and evaluation script
- `requirements.txt`: Python dependencies
- `README.md`: this file

## DVC setup

```bash
pip install dvc
pip install dvc-gdrive        # only if you use a Google Drive remote

dvc init
dvc add ./data/ ./models/
dvc remote add --default myremote gdrive://<your-drive-folder-id>
dvc push
dvc status
dvc doctor
```

If you use the Google Drive remote on Windows, the credentials file (`default.json`) is created under `C:\Users\<you>\AppData\Local`.

A `liver.yaml` GitHub Actions workflow can be placed in `.github/workflows/` to run the script on every push and publish the report with CML.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

Put `Liver_disease_data.csv` in a `data/` folder next to `main.py` first.

---

Part of [MLOPS-Projects](https://github.com/ahmedashraf792002/MLOPS-Projects) by Ahmed Ashraf.
