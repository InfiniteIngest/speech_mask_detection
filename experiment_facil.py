import json
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metadata_processing import require

SEED = 2026


def split_obs(labels, groups=None, seed=SEED):
    if groups is None:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        # Group split prevents recordings from the same group from being in both training and validation.

    splits = list(splitter.split(labels, labels, groups))
    return splits


def fit_model(estimator, X_train, y_train, scale=True):
    require(X_train.index.equals(y_train.index), "Features not aligned to labels!")

    model = clone(estimator)

    if scale:
        scaler = StandardScaler()
        model = make_pipeline(scaler, model)

    return model.fit(X_train, y_train)


def predict(model, X):
    labels = pd.Series(model.predict(X), index=X.index, name="label")
    return labels


# Accuracy score, precision, recall, f1 score, mean f1 score, nr of obs, confusion matrix:
# Mean f1 score => avg performance across all classes.
def metrics_for_classification(y_true, y_pred):
    require(y_true.index.equals(y_pred.index), "Truth not aligned to predictions!")

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1score, n_obs = precision_recall_fscore_support(y_true, y_pred, labels=[0,1])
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
def log_experiment(output, config, y_true, y_pred, model):
    output = Path(output)
    metrics = metrics_for_classification(y_true, y_pred)

    # Experiment ID:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_id = f"{config['model']}_{timestamp}"
    folder = output / exp_id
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
    predictions.to_csv(folder / "predictions.csv", index=False)

    # Save fitted model:
    joblib.dump(model, folder / "model.joblib")

    return folder
