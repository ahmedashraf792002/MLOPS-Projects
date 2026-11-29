# Bank churn detection as an MLflow Project

> Predict which bank customers will leave, track every experiment in MLflow, and serve the best model as a REST API.

## Overview

The project trains classifiers on a bank customer dataset (`dataset.csv`, target `Exited`) and logs every run to MLflow. It is packaged as an MLflow Project with a conda environment (`conda.yaml`), so anyone can reproduce a run with one command. There are three entry points, one script per model.

## Goal

Find customers likely to churn and keep the whole workflow reproducible: parameters, metrics, models and environment are all recorded by MLflow.

## Data

`dataset.csv` (a bank customer churn table; not stored in this folder). The scripts drop `RowNumber`, `CustomerId` and `Surname`, remove rows with `Age` above 80, and predict `Exited`.

## Approach

- Preprocessing pipeline with imputation, `StandardScaler`, one-hot encoding and a `DataFrameSelector` (`sklearn-features`).
- SMOTE (imbalanced-learn) to handle class imbalance, so each model is logged with and without it.
- Three entry points: `forest_script.py` (Random Forest), `logistic_script.py` (Logistic Regression) and `xgboost_script.py` (XGBoost), with command-line parameters.
- Metrics such as F1, accuracy and ROC/AUC, plus plots, logged to MLflow; models are logged as artifacts.
- `predict.ipynb` loads a logged model with `mlflow.pyfunc` and predicts on new rows.
- `mlflow-e2e-evaluation.ipynb` shows `mlflow.evaluate` on a retrieval task: it compares embedding functions on a small question set built from the MLflow documentation.

## Tech stack

Python 3.11, MLflow 2.11, scikit-learn, XGBoost, imbalanced-learn, Pandas, Seaborn (see `conda.yaml` and `requirements.txt`)

## Files

- `forest_script.py`, `logistic_script.py`, `xgboost_script.py`: one training script per model
- `utils.py`: shared helpers
- `conda.yaml`: environment used by `mlflow run`
- `predict.ipynb`: load a logged model and predict
- `mlflow-e2e-evaluation.ipynb`: evaluation with `mlflow.evaluate`

## Commands

``` bash
# Get conda channels
conda config --show channels

# Build a MLFlow project, if you use one entry point with name (main)
mlflow run . --experiment-name <exp-name> # here it is {chrun-detection}

# If you have multiple entry points
mlflow run -e forest . --experiment-name churn-detection
mlflow run -e logistic . --experiment-name churn-detection
mlflow run -e xgboost . --experiment-name churn-detection

# If you want some params instead of default values

mlflow run -e logistic . --experiment-name churn-detection -P c=3.5 -P p="l2"
mlflow run -e xgboost . --experiment-name churn-detection -P n=250 -P lr=0.15 -P d=22

```

```
## MLFLOW Models
``` bash
# serve the model via REST
mlflow models serve -m "path" --port 8000 --env-manager=local
mlflow models serve -m "file:///D:/Github/MLflow-Projects/MLFlow%20Project/mlruns/866608606363253306/77f69748cb9542cc9beb40d0817d701b/artifacts/RandomForestClassifier/with-SMOTE" --port 8000 --env-manager=local

# it will open in this link
http://localhost:8000/invocations
```

``` python
# exmaple of data to be sent


## multiple samples
{
    "dataframe_split": {
        "columns": [
            "Age",
            "CreditScore",
            "Balance",
            "EstimatedSalary",
            "Gender_Male",
            "Geography_Germany",
            "Geography_Spain",
            "HasCrCard",
            "Tenure",
            "IsActiveMember",
            "NumOfProducts"
        ],
        "data": [
            [-0.7541830079917924, 0.5780143566720919, 0.11375998165198585, -0.14673040749854463, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0],
            [-0.5605884106597949, 0.753908347743766, 0.7003528882054108, 1.6923927520037099, 0.0, 1.0, 0.0, 1.0, 9.0, 1.0, 1.0],
            [0.11699268000219652, -0.3221490094005933, 0.5222180917013974, -0.8721429873346316, 1.0, 1.0, 0.0, 1.0, 5.0, 0.0, 2.0],
            [0.6977764719981892, -0.7256705183297281, -1.2170740485175422, 0.07677206232885857, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 2.0]
        ]
    }
}
```

``` bash 
# if you want to use curl

curl -X POST \
  http://localhost:8000/invocations \
  -H 'Content-Type: application/json' \
  -d '{
    "dataframe_split": {
        "columns": [
            "Age",
            "CreditScore",
            "Balance",
            "EstimatedSalary",
            "Gender_Male",
            "Geography_Germany",
            "Geography_Spain",
            "HasCrCard",
            "Tenure",
            "IsActiveMember",
            "NumOfProducts"
        ],
        "data": [
            [-0.7541830079917924, 0.5780143566720919, 0.11375998165198585, -0.14673040749854463, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0],
            [-0.5605884106597949, 0.753908347743766, 0.7003528882054108, 1.6923927520037099, 0.0, 1.0, 0.0, 1.0, 9.0, 1.0, 1.0],
            [0.11699268000219652, -0.3221490094005933, 0.5222180917013974, -0.8721429873346316, 1.0, 1.0, 0.0, 1.0, 5.0, 0.0, 2.0],
            [0.6977764719981892, -0.7256705183297281, -1.2170740485175422, 0.07677206232885857, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 2.0]
        ]
    }
}'


# if you want to use Powershell
Invoke-RestMethod -Uri "http://localhost:8000/invocations" -Method Post -Headers @{"Content-Type" = "application/json"} -Body '{
    "dataframe_split": {
        "columns": [
            "Age",
            "CreditScore",
            "Balance",
            "EstimatedSalary",
            "Gender_Male",
            "Geography_Germany",
            "Geography_Spain",
            "HasCrCard",
            "Tenure",
            "IsActiveMember",
            "NumOfProducts"
        ],
        "data": [
            [-0.7541830079917924, 0.5780143566720919, 0.11375998165198585, -0.14673040749854463, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0],
            [-0.5605884106597949, 0.753908347743766, 0.7003528882054108, 1.6923927520037099, 0.0, 1.0, 0.0, 1.0, 9.0, 1.0, 1.0],
            [0.11699268000219652, -0.3221490094005933, 0.5222180917013974, -0.8721429873346316, 1.0, 1.0, 0.0, 1.0, 5.0, 0.0, 2.0],
            [0.6977764719981892, -0.7256705183297281, -1.2170740485175422, 0.07677206232885857, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 2.0]
        ]
    }
}'

```

```

---

Part of [MLOPS-Projects](https://github.com/ahmedashraf792002/MLOPS-Projects) by Ahmed Ashraf.
