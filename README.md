# ⚙️ MLOps-Projects

Small, hands-on **MLOps** projects: experiment tracking with MLflow, data and model versioning with DVC, and CI reports with CML. Each folder is a complete example you can read and run.

## What is inside

Three folders: two versions of a liver-disease classifier set up for DVC and CML (the second adds a stored metrics report), and an `MLflow-Projects` folder with a churn-detection MLflow Project plus a step-by-step MLflow tracking tutorial.

## Projects

| # | Project | What it does |
|---|---|---|
| 1 | [01- ML Exp with CML Tool](./01-%20ML%20Exp%20with%20CML%20Tool) | Liver-disease classifier script prepared for CML (Continuous Machine Learning) reports and DVC data/model versioning. |
| 2 | [02- ML Exp with DVC & CML](./02-%20ML%20Exp%20with%20DVC%20%26%20CML) | Same liver-disease experiment with DVC remote setup and a saved `metrics.txt` evaluation report. |
| 3 | [MLflow-Projects](./MLflow-Projects) | MLflow Project for bank churn detection (random forest, logistic regression, XGBoost), model serving over REST, and 15 small scripts that teach MLflow tracking. |

## Skills and tools

- **Language:** Python
- **Experiment tracking:** MLflow (runs, metrics, parameters, artifacts, model registry-style logging, serving)
- **Data and model versioning:** DVC with Google Drive remote
- **CI for ML:** CML (GitHub Actions workflow)
- **ML libraries:** scikit-learn, XGBoost, imbalanced-learn (SMOTE)

## How to use this repo

Each project lives in its own folder with its own README (overview, data, approach, results, files). Notebooks were written for Kaggle or Colab; datasets are not included, so each README names the source to download from.

## Author

**Ahmed Ashraf**. More work: [github.com/ahmedashraf792002](https://github.com/ahmedashraf792002).
