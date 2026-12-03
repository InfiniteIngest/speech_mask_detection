import pandas as pd
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from catboost import CatBoostClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.base import clone
from time import perf_counter

from experiment_facil import SEED, fit_model, predict, metrics_for_classification, log_experiment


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
    gamma_vals = ['scale',0.1]

    for C in C_vals:
        for gamma in gamma_vals:
            rbf_svm = SVC(kernel="rbf", C=C, gamma=gamma, cache_size=512, random_state=SEED)
            models.append(("rbf_svm",rbf_svm,True))

    return models


def catboost_model():
    # Catboost:
    catboost = CatBoostClassifier(iterations=400, loss_function='Logloss', eval_metric='Accuracy',
                                  random_state=SEED, verbose=False, allow_writing_files=False, thread_count=3)

    # Hyperparameter tuning:
    param_grid = {
        "learning_rate": [0.03, 0.08],
        "depth": [4, 6],
    } # 4 combinations to find the best estimator.

    grid_search = GridSearchCV(estimator=catboost, param_grid=param_grid, scoring='accuracy', cv=3, refit=True)
    model = [("catboost",grid_search,False)]

    return model


# -----------------------------------------------------------------------------------------------------------------


def train_model(estimator, X_train, y_train, scale):
    # For Catboost:
    if type(estimator) == GridSearchCV:
        grid_search = clone(estimator)
        trained_model = grid_search.fit(X_train, y_train)
    else:
        # For other models:
        trained_model = fit_model(estimator, X_train, y_train, scale=scale)

    return trained_model


def pred_scores(model, X):
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X) # For SVM.

    elif hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:,1]

    else:
        raise ValueError("Model doesn't have decision_function or predict_proba!")

    return scores


def model_params(estimator):
    # For Catboost:
    if type(estimator) == GridSearchCV:
        params = {
            "estimator": estimator.estimator.get_params(),
            "param_grid": estimator.param_grid,
            "cv": estimator.cv,
            "scoring": estimator.scoring
        }
    else:
        params = estimator.get_params()

    return params


# -----------------------------------------------------------------------------------------------------------------


def log_failed_eval(output, name, features, params, err):
    fail_pth = Path(output) / "failed_evals.csv"

    failed_eval = {
        "model": name,
        "features": features,
        "params": repr(params),
        "error": str(err),
    }

    pd.DataFrame([failed_eval]).to_csv(fail_pth, mode="a", header=False, index=False)


def eval_model(name, estimator, scale, X, labels, splits, features, config, output):
    start = perf_counter()
    params = model_params(estimator)
    full_config = config | {
        "model": name,
        "features": features,
        "scale": scale,
        "params": params,
        "split_strategy": "stratified_group_3_fold",
        "seed": SEED,
        "decision": "evaluated"
    }

    # Init pred && score containers:
    predictions = pd.Series(index=labels.index, dtype=float, name="label")
    prediction_scores = pd.Series(index=labels.index, dtype=float, name="score")

    # Init exp lists:
    fold_scores = []
    best_params_by_fold = []

    # Cross validation:
    try:
        for train_index, valid_index in splits:
            # Separate training and validation data:
            X_train = X.iloc[train_index]
            X_valid = X.iloc[valid_index]
            y_train = labels.iloc[train_index]
            y_valid = labels.iloc[valid_index]

            # Train model w training data:
            model = train_model(estimator, X_train, y_train, scale)

            # For Catboost:
            if type(estimator) == GridSearchCV:
                best_params_by_fold.append(model.best_params_)
                model = model.best_estimator_

            # Predict w validation data:
            y_pred = predict(model, X_valid)
            predictions.iloc[valid_index] = y_pred.to_numpy()
            prediction_scores.iloc[valid_index] = pred_scores(model, X_valid)

            # Accuracy score:
            metrics = metrics_for_classification(y_valid, y_pred)
            fold_scores.append(metrics["accuracy"])

    except Exception as err:
        log_failed_eval(output, name, features, params, err)
        raise

    # Sum-up evaluation:
    predictions = predictions.astype(int)

    # Update config:
    full_config.update({
        "fold_scores": fold_scores,
        "time_seconds": perf_counter() - start
    })
    if best_params_by_fold:
        full_config["best_params_by_fold"] = best_params_by_fold

    folder = log_experiment(output, full_config, labels, predictions, prediction_scores)

    print(name)
    print(features)
    print(params)
    print("-------------------------------")


# -----------------------------------------------------------------------------------------------------------------


# Retrain the best model:
def fit_best(run, feature_matrices, labels):
    config = run["config"]
    estimator = run["estimator"]
    scale = config["scale"]
    X = feature_matrices[config["features"]]

    # Train on entire training data:
    model = train_model(estimator, X, labels, scale)

    # For Catboost:
    if type(estimator) == GridSearchCV:
        model = model.best_estimator_

    return model