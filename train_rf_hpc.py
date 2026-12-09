"""Random Forest hyperparameter search for machine failure prediction, written to run as an HPC batch job.

Project: early fault detection in hospital electromechanical equipment (infant warmer case study).
Dataset: AI4I 2020 Predictive Maintenance Dataset (UCI id 601), read from ai4i2020.csv.
The grid search (18 settings x 5-fold cross-validation = 90 model fits) is spread across the CPU cores
that the scheduler gave to this job.
"""
import json
import os
import platform
import re
import socket
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["Air temperature", "Process temperature", "Rotational speed", "Torque", "Tool wear"]
CATEGORICAL = ["Type"]
CSV_FILE = "ai4i2020.csv"
OUT_DIR = Path("results")


def load_data():
    """Read the local CSV (preferred on HPC). Falls back to downloading if the CSV is missing."""
    if Path(CSV_FILE).exists():
        df = pd.read_csv(CSV_FILE)
        # The UCI CSV has units in the column names, e.g. "Air temperature [K]": remove them.
        df.columns = [re.sub(r"\s*\[.*?\]", "", c).strip() for c in df.columns]
        return df
    try:
        from ucimlrepo import fetch_ucirepo
        data = fetch_ucirepo(id=601)
        return pd.concat([data.data.features, data.data.targets], axis=1)
    except Exception as err:
        raise SystemExit(
            f"Could not find {CSV_FILE} and could not download the data ({err}). "
            "Run prepare_data.py on a machine with internet access and copy ai4i2020.csv here."
        )


def main():
    start = time.time()
    # CPUs given to this job by the scheduler (Slurm sets this variable); 1 if run interactively
    n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

    print("=== Job information ===")
    print("Job ID          :", os.environ.get("SLURM_JOB_ID", "not running under Slurm"))
    print("Node            :", socket.gethostname())
    print("CPUs for job    :", n_cpus, "| CPUs on node:", os.cpu_count())
    print("Python / sklearn:", platform.python_version(), "/", sklearn.__version__)

    df = load_data()
    X = df[NUMERIC + CATEGORICAL].copy()
    X[NUMERIC] = X[NUMERIC].astype(float)
    y = df["Machine failure"]
    print("Data shape      :", df.shape, "| failure rate: %.2f%%" % (y.mean() * 100))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    pipe = Pipeline([
        ("prep", ColumnTransformer([("num", StandardScaler(), NUMERIC),
                                    ("cat", OneHotEncoder(), CATEGORICAL)])),
        # n_jobs=1 inside the forest: the parallelism comes from the grid search below
        ("model", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1)),
    ])
    grid = {
        "model__n_estimators": [100, 200, 400],
        "model__max_depth": [None, 8, 16],
        "model__min_samples_leaf": [1, 5],
    }
    search = GridSearchCV(pipe, grid, scoring="f1", n_jobs=n_cpus,
                          cv=StratifiedKFold(5, shuffle=True, random_state=42))

    print("\n=== Running grid search (18 settings x 5 folds = 90 fits) ===")
    t0 = time.time()
    search.fit(X_train, y_train)
    search_time = time.time() - t0

    best = search.best_estimator_
    pred = best.predict(X_test)
    prob = best.predict_proba(X_test)[:, 1]
    results = {
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "node": socket.gethostname(),
        "cpus_for_job": n_cpus,
        "best_params": search.best_params_,
        "cv_best_f1": round(search.best_score_, 4),
        "test_precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "test_recall": round(recall_score(y_test, pred), 4),
        "test_f1": round(f1_score(y_test, pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, prob), 4),
        "confusion_matrix [[TN, FP], [FN, TP]]": confusion_matrix(y_test, pred).tolist(),
        "grid_search_seconds": round(search_time, 1),
        "total_seconds": round(time.time() - start, 1),
    }

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    joblib.dump({"model": best, "sklearn_version": sklearn.__version__,
                 "features": NUMERIC + CATEGORICAL}, OUT_DIR / "failure_model_hpc.joblib", compress=3)

    print("\n=== Results ===")
    print(json.dumps(results, indent=2))
    print("\nSaved results/metrics.json and results/failure_model_hpc.joblib")
    print("JOB COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
