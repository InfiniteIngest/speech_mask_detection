import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from catboost import CatBoostClassifier
from sklearn.base import clone
from time import perf_counter
import torch
from torch import nn
from experiment_facil import SEED, fit_model, metrics_for_classification, log_experiment


# (name, model, apply scaling)

def basic_models():
    models = []

    # kNN w Euclidean dist:
    k_vals = [3, 7, 15]

    for k in k_vals:
        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        models.append(("knn",knn,True))

    # Linear SVM:
    linear_svm = SVC(kernel="linear", C=1, cache_size=512, random_state=SEED)
    models.append(("linear_svm",linear_svm,True))

    # RBF SVM:
    C_vals = [0.1, 1, 10]
    gamma_vals = ['scale',0.01]

    for C in C_vals:
        for gamma in gamma_vals:
            rbf_svm = SVC(kernel="rbf", C=C, gamma=gamma, cache_size=512, random_state=SEED)
            models.append(("rbf_svm",rbf_svm,True))

    return models


# Catboost:
def catboost_models():
    models = []

    learning_rates = [0.03, 0.08]
    depths = [4, 6]

    for learning_rate in learning_rates:
        for depth in depths:
            catboost = CatBoostClassifier(iterations=400,loss_function="Logloss",eval_metric="Accuracy",
                                          learning_rate=learning_rate,depth=depth,random_state=SEED,verbose=False,
                                          allow_writing_files=False,thread_count=3)
            models.append(("catboost",catboost,False))

    return models


# CNN:
def cnn_models(seed=SEED):
    models = []
    learning_rates = [1e-3, 3e-4]

    for learning_rate in learning_rates:
        params = {
            "learning_rate": learning_rate,
            "weight_decay": 1e-4, # AdamW.
            "dropout": 0.25,
            "batch_size": 64,
            "epochs": 30,
            "patience": 5,
            "early_stop": True,
            "seed": seed
        }

        cnn = ("cnn",{"name":"cnn", "params":params},False)
        models.append(cnn)

    return models


# 2-GMM:
def gmm_models():
    models = []
    components = [8,16,32]

    for component in components:
        params = {
            "n_components": component, # Gaussian components per class.
            "covariance_type": "diag",
            "reg_covar": 1e-5, # Add to cov diagonal during fitting.
            "max_iter": 100,
            "n_frames": 32, # MFCC frames.
            "seed": SEED
        }

        gmm = ("2_gmm",{"name":"2_gmm","params":params},False)
        models.append(gmm)

    return models


# -----------------------------------------------------------------------------------------------------------------


def train_model(estimator, X_train, y_train, scale):
    if type(X_train) is pd.DataFrame:
        trained_model = fit_model(estimator,X_train,y_train,scale=scale)
    else:
        trained_model = clone(estimator).fit(X_train, y_train.to_numpy()) # For frame based models.

    return trained_model


def sel_rows(X, ins):
    if type(X) is pd.DataFrame:
        return X.iloc[ins]
    else:
        return X[ins]


def pred_scores(model, X):
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X) # For SVM.
    else:
        scores = model.predict_proba(X)[:,1]

    return scores


def predict_model(model, X, idx):
    y_pred = pd.Series(np.asarray(model.predict(X)).ravel(),index=idx,name="label")
    scores = pd.Series(np.asarray(pred_scores(model, X)).ravel(),index=idx,name="score")
    return y_pred.astype(int), scores


# -----------------------------------------------------------------------------------------------------------------


def log_failed_eval(output, name, features, params, err):
    fail_pth = Path(output) / "failed_evals.csv"

    failed_eval = {
        "model": name,
        "features": features,
        "params": repr(params),
        "error": str(err),
    }

    pd.DataFrame([failed_eval]).to_csv(fail_pth, mode="a", header=not fail_pth.exists(), index=False)


def eval_model(name, estimator, scale, X, labels, splits, features, config, output, split_strategy="stratified_3_fold"):
    start = perf_counter()
    params = estimator.get_params()
    full_config = config | {
        "model": name,
        "features": features,
        "scale": scale,
        "params": params,
        "split_strategy": split_strategy,
        "seed": SEED
    }

    # Init pred && score containers:
    predictions = pd.Series(index=labels.index, dtype=float, name="label")
    prediction_scores = pd.Series(index=labels.index, dtype=float, name="score")

    # Init exp lists:
    fold_scores = []
    fold_epochs = []
    fold_history = []

    # Cross validation:
    try:
        for train_index, valid_index in splits:
            # Separate training and validation data:
            X_train = sel_rows(X, train_index)
            X_valid = sel_rows(X, valid_index)
            y_train = labels.iloc[train_index]
            y_valid = labels.iloc[valid_index]

            # Train model w training data:
            model = train_model(estimator, X_train, y_train, scale)

            # Predict w validation data:
            y_pred, scores = predict_model(model, X_valid, y_valid.index)
            predictions.iloc[valid_index] = y_pred.to_numpy()
            prediction_scores.iloc[valid_index] = scores.to_numpy()

            # Accuracy score:
            metrics = metrics_for_classification(y_valid, y_pred)
            fold_scores.append(metrics["accuracy"])

            if hasattr(model, "best_epoch_"):
                fold_epochs.append(model.best_epoch_)
                fold_history.append(model.history_)


        # Sum-up evaluation:
        predictions = predictions.astype(int)

        # Update config:
        full_config.update({
            "fold_scores": fold_scores,
            "time_seconds": perf_counter() - start
        })

        if fold_epochs:
            full_config["fold_epochs"] = fold_epochs
            full_config["fold_history"] = fold_history

        folder = log_experiment(output, full_config, labels, predictions, prediction_scores)
        print(name)
        print(features)
        print(params)
        print("-------------------------------")

        result = {
            "config": full_config,
            "estimator": estimator,
            "folder": folder,
            "predictions": predictions,
            "scores": prediction_scores
        }
        return result

    except Exception as err:
        log_failed_eval(output, name, features, params, err)
        raise


# -----------------------------------------------------------------------------------------------------------------


# Retrain the best model:
def fit_best(run, feature_matrices, labels):
    config = run["config"]
    estimator = clone(run["estimator"])

    if "fold_epochs" in config:
        estimator.set_params(epochs=max(1,int(np.median(config["fold_epochs"]))), early_stop=False) # Stop for CNN.

    X = feature_matrices[config["features"]]
    scale = config["scale"]
    trained_model = train_model(estimator, X, labels, scale)
    return trained_model


# -----------------------------------------------------------------------------------------------------------------


# Construct block of neural network layers:
def block_of_nn(in_channels, out_channels):
    convolution = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1) # 3x3 neighborhood.
    normalization = nn.BatchNorm3d(out_channels)
    activation = nn.ReLU() # rectified linear unit activation.
    pooling = nn.MaxPool2d(2)

    block = nn.Sequential(convolution, normalization, activation, pooling)
    return block


# Build CNN:
def build_cnn(dropout):
    block_1 = block_of_nn(1, 32) # In: log-Mel spectrogram. Out: 32 feature maps.
    block_2 = block_of_nn(32, 64) # In: 32 feature maps. Out: 64 new feature maps.
    block_3 = block_of_nn(64, 128) # Expand the nr of feature maps to 128.

    pooling = nn.AdaptiveAvgPool2d((4, 1)) # 4x1 output.
    flat = nn.Flatten()
    drop = nn.Dropout(dropout)
    linear = nn.Linear(128*4, 1)

    cnn_build = nn.Sequential(block_1, block_2, block_3, pooling, flat, drop, linear)
    return cnn_build


# Normalize CNN inputs (each Mel band):
def norma_cnn_ins(X, mean, std):
    normalized = (X.astype(np.float32) - mean) / std
    normalized_bands = torch.from_numpy(normalized[:,None])
    return normalized_bands


# Training/validation epoch:
def cnn_epoch(nn, loader, loss_fn, device, optimizer=None): # When optimizer=None func does eval instead of training.
    training = optimizer is not None
    nn.train(training) # Switch train/eval mode.
    loss_sum = 0.0

    with torch.set_grad_enabled(training):
        # X => spectrogram tensors.
        # y => labels.
        for X, y in loader:
            X, y = X.to(device), y.to(device)

            if training:
                optimizer.zero_grad()

            logits = nn(X).ravel()
            loss = loss_fn(logits, y)

            if training:
                loss.backward()
                optimizer.step()

            loss_sum += loss.item() * len(y)

    mean_loss = loss_sum / len(loader.dataset)
    return mean_loss