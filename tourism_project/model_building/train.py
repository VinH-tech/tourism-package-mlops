"""
Model Training with Experiment Tracking
---------------------------------------
1. Load the train/test splits produced by the data-prep job
   (downloaded from the "data-splits" workflow artifact).
2. Build a preprocessing + XGBoost pipeline and tune it with GridSearchCV.
3. Log every candidate's parameters and CV score, plus the best model's
   parameters and test metrics, to MLflow.
4. Evaluate the best model and apply a quality gate: if it is not good
   enough the script fails, so the workflow never commits a weak model.
5. Save the best pipeline to tourism_project/deployment/ for the workflow
   to commit into the repository (the Streamlit app loads it from there),
   plus a small model report (run ID, source commit, scores).
"""
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------- Configuration ----------------
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "tourism-package-prediction"
MODEL_DIR = "tourism_project/deployment"
MODEL_PATH = os.path.join(MODEL_DIR, "best_tourism_model_v1.joblib")
REPORT_PATH = os.path.join(MODEL_DIR, "model_report.json")

# Probability above which a customer is flagged as a likely buyer.
# Slightly below 0.5 because missing a real buyer costs more than one
# extra call to a customer who does not buy.
CLASSIFICATION_THRESHOLD = 0.45

# Quality gate: minimum test-set performance required to ship the model
MIN_TEST_RECALL = 0.60
MIN_TEST_F1 = 0.55

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# ---------------- 1. Load data from the workflow artifact ----------------
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze("columns")
ytest = pd.read_csv("ytest.csv").squeeze("columns")
print(f"Train: {Xtrain.shape}  Test: {Xtest.shape}")

# ---------------- 2. Define features, preprocessing and model ----------------
numeric_features = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting",
    "MonthlyIncome",
]
categorical_features = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus",
]

# Scale numeric columns, one-hot encode categoricals. handle_unknown="ignore"
# means an unseen category at prediction time does not crash the app.
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
)

# Only ~19% of customers buy, so weight the positive class by the imbalance
scale_pos_weight = (ytrain == 0).sum() / (ytrain == 1).sum()
print(f"scale_pos_weight = {scale_pos_weight:.2f}")

xgb_model = xgb.XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)

# Hyperparameter grid (names are prefixed with the pipeline step name)
param_grid = {
    "xgbclassifier__n_estimators": [100, 200],
    "xgbclassifier__max_depth": [3, 5, 7],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__colsample_bytree": [0.6, 0.8],
    "xgbclassifier__reg_lambda": [1, 5],
}

model_pipeline = make_pipeline(preprocessor, xgb_model)

# ---------------- 3. Tune and track ----------------
with mlflow.start_run(run_name="xgb-gridsearch") as parent_run:
    grid_search = GridSearchCV(
        model_pipeline,
        param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1",   # balances catching buyers (recall) and call cost (precision)
        n_jobs=-1,
    )
    grid_search.fit(Xtrain, ytrain)

    # Log every parameter combination as a nested child run
    results = grid_search.cv_results_
    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"candidate-{i:02d}", nested=True):
            mlflow.log_params({k.replace("xgbclassifier__", ""): v
                               for k, v in params.items()})
            mlflow.log_metric("cv_mean_f1", results["mean_test_score"][i])
            mlflow.log_metric("cv_std_f1", results["std_test_score"][i])

    # Log the winning parameters on the parent run
    best_params = {k.replace("xgbclassifier__", ""): v
                   for k, v in grid_search.best_params_.items()}
    mlflow.log_params(best_params)
    mlflow.log_param("classification_threshold", CLASSIFICATION_THRESHOLD)
    mlflow.log_param("scale_pos_weight", round(float(scale_pos_weight), 3))
    mlflow.log_metric("best_cv_f1", grid_search.best_score_)
    print(f"\nBest CV F1: {grid_search.best_score_:.4f}")
    print(f"Best parameters: {best_params}")

    # ---------------- 4. Evaluate ----------------
    best_model = grid_search.best_estimator_

    def evaluate(X, y, split):
        proba = best_model.predict_proba(X)[:, 1]
        pred = (proba >= CLASSIFICATION_THRESHOLD).astype(int)
        metrics = {
            f"{split}_accuracy": accuracy_score(y, pred),
            f"{split}_precision": precision_score(y, pred),
            f"{split}_recall": recall_score(y, pred),
            f"{split}_f1": f1_score(y, pred),
            f"{split}_roc_auc": roc_auc_score(y, proba),
        }
        print(f"\n===== {split.upper()} classification report =====")
        print(classification_report(y, pred, digits=3))
        print("Confusion matrix [[TN FP] [FN TP]]:")
        print(confusion_matrix(y, pred))
        return metrics

    train_metrics = evaluate(Xtrain, ytrain, "train")
    test_metrics = evaluate(Xtest, ytest, "test")
    mlflow.log_metrics({**train_metrics, **test_metrics})

    print("\nSummary metrics:")
    for k, v in {**train_metrics, **test_metrics}.items():
        print(f"  {k:<16} {v:.4f}")

    # Quality gate: stop the pipeline before the commit step if too weak
    if (test_metrics["test_recall"] < MIN_TEST_RECALL
            or test_metrics["test_f1"] < MIN_TEST_F1):
        mlflow.set_tag("quality_gate", "failed")
        print(f"\n[FAIL] Quality gate not met (need recall >= {MIN_TEST_RECALL}"
              f" and F1 >= {MIN_TEST_F1}). Model will NOT be saved.")
        sys.exit(1)
    mlflow.set_tag("quality_gate", "passed")
    print("\n[OK] Quality gate passed.")

    # ---------------- 5. Save the best model ----------------
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    mlflow.log_artifact(MODEL_PATH, artifact_path="model")
    print(f"Best model saved to {MODEL_PATH}")
    print(f"MLflow run id: {parent_run.info.run_id}")

    # Model report: which run produced this model, from which code, and how
    # well it scored. It changes on every run, so the pipeline always commits
    # a record of the latest training even when the model file is identical.
    report = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "mlflow_run_id": parent_run.info.run_id,
        "source_commit": os.getenv("GITHUB_SHA", "local run"),
        "model_file": os.path.basename(MODEL_PATH),
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "best_params": best_params,
        "best_cv_f1": round(float(grid_search.best_score_), 4),
        "test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)
    mlflow.log_artifact(REPORT_PATH, artifact_path="model")
    print(f"Model report saved to {REPORT_PATH}")
