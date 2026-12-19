# Tourism Package Prediction: Machine Learning Operations (MLOps) Pipeline

"Visit with Us" wants to know which customers are likely to buy its new Wellness Tourism Package *before* the sales team picks up the phone. This repo holds the full answer: a model that scores each customer, a GitHub Actions pipeline that rebuilds it on every push, and a Streamlit app that serves it.

**Live app:** https://tourism-package-predictor-vh.streamlit.app

## How it works

Every push to `main` runs `.github/workflows/pipeline.yml`. That's three jobs, in order:

1. **register-dataset** checks `tourism_project/data/tourism.csv` (columns, row count, target values, unique IDs). A bad file stops everything here.
2. **data-prep** cleans the data and makes a stratified 80/20 train/test split. The split files move to the next job as a workflow artifact.
3. **model-training** tunes an Extreme Gradient Boosting (XGBoost) model with 48 settings and 5-fold cross-validation, logging every run to MLflow. The model then has to clear two checks: a quality gate (test recall ≥ 0.60 and F1 ≥ 0.55) and an app smoke test. Only then does the job commit it back to `main`.

Streamlit Community Cloud watches `main`. When the new model lands, the app picks it up.

## Results on 803 unseen customers

| Metric | Score |
|---|---|
| Recall (buyers we catch) | 0.83 |
| Precision (flagged customers who buy) | 0.87 |
| F1 | 0.85 |
| Area under the receiver operating characteristic curve (ROC-AUC) | 0.96 |

For comparison, about 19% of customers bought when the team called without any targeting.

## Folder layout

```
.github/workflows/pipeline.yml        the build-and-deploy pipeline
tourism_project/
  data/tourism.csv                    raw dataset (never edited by hand)
  model_building/
    data_register.py                  job 1: validate the dataset
    prep.py                           job 2: clean and split
    train.py                          job 3: tune, track, evaluate, save
  deployment/
    app.py                            Streamlit app
    requirements.txt                  app dependencies (pinned)
    best_tourism_model_v1.joblib      model committed by the pipeline
    model_report.json                 run ID, source commit and scores for that model
  tests/test_app.py                   app smoke test run before each commit
  requirements.txt                    pipeline dependencies (pinned)
```

## Run it yourself

Python 3.11 everywhere: in Colab, in GitHub Actions and on Streamlit Cloud. The libraries are pinned to the same versions in both requirements files, so a model saved in one place loads in the others.

```bash
pip install -r tourism_project/requirements.txt
python tourism_project/model_building/data_register.py
python tourism_project/model_building/prep.py
mlflow ui --port 5000 &          # tracking server
python tourism_project/model_building/train.py
streamlit run tourism_project/deployment/app.py
```
