import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from metadata_processing import require

SEED = 2026


def split_obs(labels, groups=None, seed=SEED):
    if groups is None:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        # Group split prevents recordings in the same group from being in both training and validation.

    splits = list(splitter.split(labels, labels, groups))
    return splits


# def split_obs(labels, seed=SEED):
#     splitter = StratifiedKFold(
#         n_splits=3,
#         shuffle=True,
#         random_state=seed
#     )
#
#     splits = list(splitter.split(labels, labels))
#     return splits


def fit_model(estimator, X_train, y_train, scale=True):
    require(X_train.index.equals(y_train.index), "Features not aligned to labels!")

    model = clone(estimator)

    if scale:
        scaler = StandardScaler()
        model = make_pipeline(scaler, model)

    fitted_model = model.fit(X_train, y_train)
    return fitted_model


# Accuracy score, precision, recall, f1 score, mean f1 score, nr of obs, confusion matrix:
def metrics_for_classification(y_true, y_pred):
    require(y_true.index.equals(y_pred.index), "Truth not aligned with predictions!")

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1score, n_obs = precision_recall_fscore_support(y_true, y_pred, labels=[0,1], zero_division=0)
    mean_f1score = f1score.mean()
    conf_matrix = confusion_matrix(y_true, y_pred, labels=[0,1])

    result = {
        "accuracy": float(accuracy),
        "precision_0": float(precision[0]),
        "precision_1": float(precision[1]),
        "recall_0": float(recall[0]),
        "recall_1": float(recall[1]),
        "f1_score_0": float(f1score[0]),
        "f1_score_1": float(f1score[1]),
        "mean_f1_score": float(mean_f1score),
        "n_obs_0": float(n_obs[0]),
        "n_obs_1": float(n_obs[1]),
        "confusion_matrix": conf_matrix.tolist()
    }

    return result


# Log experiment runs:
def log_experiment(output, config, y_true, y_pred, scores=None, model=None):
    output = Path(output)
    metrics = metrics_for_classification(y_true, y_pred)

    # Experiment run ID:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S_f%")
    run_id = f"{config['model']}_{timestamp}"
    folder = output / run_id
    folder.mkdir(parents=True, exist_ok=False)

    # Save experiment configuration:
    config_path = folder / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Save metrics for classification:
    metrics_path = folder / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save experiment predictions:
    predictions = pd.DataFrame({
        "name": y_true.index,
        "true": y_true.to_numpy(),
        "prediction": y_pred.to_numpy()
    })

    if scores is not None:
        predictions["score"] = scores.to_numpy()

    predictions.to_csv(folder / "predictions.csv", index=False)
    pd.DataFrame(metrics["confusion_matrix"], index=[0,1], columns=[0,1]).to_csv(folder / "confusion_matrix.csv")

    # Save experiment run as CSV:
    experiments_path = metrics_path = folder / "experiments.csv"

    # Store config:
    record = {
        "run_id": run_id,
        "model": config["model"],
        "features": config["features"],
        "split_strategy": config["split_strategy"],
        "params": json.dumps(config["params"]),
        "time_seconds": config["time_seconds"]
    }

    # Add evaluation metrics:
    for key, value in metrics.items():
        if key != "confusion_matrix":
            record[key] = value

    # Append experiment to CSV:
    pd.DataFrame([record]).to_csv(experiments_path,mode="a",header=not experiments_path.exists(),index=False)

    # Save fitted model:
    if model is not None:
        joblib.dump(model, folder / "model.joblib")

    return folder
