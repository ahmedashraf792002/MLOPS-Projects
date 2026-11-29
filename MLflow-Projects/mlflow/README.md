# MLflow tracking tutorial scripts

> Fifteen small, numbered Python scripts that walk through MLflow from the first experiment to model inference.

## Overview

Each script does one thing with MLflow, so you can read them in order. Shared helpers (creating or fetching an experiment safely) live in `mlflow_utils.py`. The model examples use a synthetic dataset from `make_classification` and a `RandomForestClassifier`.

## Goal

Learn the MLflow tracking API by example.

## What each script covers

| Script | Topic |
|---|---|
| `01_create_experiment.py` | Create an experiment with an artifact location and tags |
| `02_retrieve_experiments.py` | Look up experiments |
| `03_deleting_experiments.py` | Delete experiments |
| `04_mlflow_runs.py`, `05_mflow_runs2.py`, `06_mlflow_runs3.py` | Start and manage runs |
| `07_logging_parameters.py` | Log parameters |
| `08_logging_metrics.py` | Log metrics |
| `09_logging_artifacts.py`, `10_logging_artifacts2.py` | Log files as artifacts |
| `11_logging_images.py` | Log ROC, precision-recall and confusion-matrix plots |
| `12_logging_models.py`, `13_logging_models.py` | Log a trained scikit-learn model with its signature |
| `14_inference.py`, `15_inference2.py` | Load a logged model and predict |

## Tech stack

Python, scikit-learn, Pandas, Matplotlib (see `requirements.txt`)

## How to run

```bash
pip install -r requirements.txt
mlflow ui                      # in one terminal, opens the tracking UI
python 01_create_experiment.py # then run the scripts in order
```

The inference scripts need a run ID from one of your own logged models, so edit the `model_uri` value in them first.

---

Part of [MLOPS-Projects](https://github.com/ahmedashraf792002/MLOPS-Projects) by Ahmed Ashraf.
