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
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from audio_processing import sample_mfcc_frames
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
    C_vals = [1, 3, 10, 30]
    gamma_vals = ['scale', 0.0003, 0.003, 0.01]

    for C in C_vals:
        for gamma in gamma_vals:
            rbf_svm = SVC(kernel="rbf", C=C, gamma=gamma, cache_size=512, random_state=SEED)
            models.append(("rbf_svm",rbf_svm,True))

    return models


# Catboost:
def catboost_models():
    models = []

    # (iterations, learning rate, depth)
    configs = [
        (400, 0.03, 4),
        (400, 0.03, 6),
        (400, 0.08, 4),
        (400, 0.08, 6),
        (800, 0.05, 6),
        (1200, 0.03, 6),
        (1000, 0.05, 8),
        (1500, 0.02, 5)
    ]

    for iterations, learning_rate, depth in configs:

        catboost = CatBoostClassifier(
            iterations=iterations,
            loss_function="Logloss",
            eval_metric="Accuracy",
            learning_rate=learning_rate,
            depth=depth,
            random_state=SEED,
            verbose=False,
            allow_writing_files=False,
            thread_count=3
        )

        models.append(("catboost",catboost,False))

    return models


# CNN w frequency pooling config:
def cnn_models(seed=SEED,pool_freqs=(4,8)):
    models = []
    learning_rates = [1e-3, 3e-4]

    for pool_freq in pool_freqs:
        for learning_rate in learning_rates:
            params = {
                "learning_rate": learning_rate,
                "weight_decay": 1e-4, # AdamW.
                "dropout": 0.25,
                "batch_size": 64,
                "epochs": 30,
                "patience": 5,
                "early_stop": True,
                "seed": seed,
                "pool_freq": pool_freq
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

        # Compare OG frame log-likelihood mean ratios to mean 10% trimmed:
        for trim in (0.0, 0.1):
            gmm = ("2_gmm", {"name": "2_gmm", "params": params | {"trim": trim}}, False)
            models.append(gmm)

    return models


# -----------------------------------------------------------------------------------------------------------------


def model_params(model):
    if isinstance(model, dict):
        return model["params"]
    return model.get_params()


def train_model(estimator, X_train, y_train, scale):
    if type(estimator) is dict:
        if estimator["name"] == "cnn":
            trained_cnn = fit_cnn(X_train, y_train, estimator["params"])
            return trained_cnn

        if estimator["name"] == "2_gmm":
            trained_gmm = fit_gmm(X_train,y_train,estimator["params"])
            return trained_gmm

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
    if type(model) is dict:
        if model["name"] == "cnn":
            cnn_scores = cnn_pred_scores(model,X)
            return cnn_scores

        if model["name"] == "2_gmm":
            gmm_scores = gmm_pred_scores(model,X)
            return gmm_scores

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X) # For SVM.
    else:
        scores = model.predict_proba(X)[:,1]

    return scores


def predict_model(model, X, idx):
    scores = pd.Series(np.asarray(pred_scores(model, X)).ravel(),index=idx,name="score")

    if type(model) is dict:
        y_pred = (scores > 0).astype(int).rename("label") # cnn && 2-gmm => threshold=0.
    else:
        y_pred = pd.Series(np.asarray(model.predict(X)).ravel(), index=idx, name="label")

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
    params = model_params(estimator)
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

            if type(model) is dict and model["name"] == "cnn":
                fold_epochs.append(model["best_epoch"])
                fold_history.append(model["history"])
            elif hasattr(model, "best_epoch_"):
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


def fit_best(run, feature_matrices, labels):
    config = run["config"]
    estimator = run["estimator"]

    if type(estimator) is dict: # cnn && 2-gmm.
        if "fold_epochs" in config:
            params = estimator["params"] | {"epochs": max(1, int(np.median(config["fold_epochs"]))),"early_stop": False}
            estimator = estimator | {"params": params}
    else:
        estimator = clone(estimator)
        if "fold_epochs" in config:
            estimator.set_params(epochs=max(1,int(np.median(config["fold_epochs"]))), early_stop=False)

    X = feature_matrices[config["features"]]
    scale = config["scale"]
    trained_model = train_model(estimator, X, labels, scale)
    return trained_model


# -----------------------------------------------------------------------------------------------------------------


# Construct block of neural network layers:
def block_of_nn(in_channels, out_channels):
    convolution = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1) # 3x3 neighborhood.
    normalization = nn.BatchNorm2d(out_channels)
    activation = nn.ReLU() # rectified linear unit activation.
    pooling = nn.MaxPool2d(2)

    block = nn.Sequential(convolution, normalization, activation, pooling)
    return block


# Build CNN:
# pool_freq=4 => 128*4=512 input feats.
# pool_freq=8 => 128*8=1024 input feats. ...
def build_cnn(dropout,pool_freq=4):
    block_1 = block_of_nn(1, 32) # In: log-Mel spectrogram. Out: 32 feature maps.
    block_2 = block_of_nn(32, 64) # In: 32 feature maps. Out: 64 new feature maps.
    block_3 = block_of_nn(64, 128) # Expand the nr of feature maps to 128.

    pooling = nn.AdaptiveAvgPool2d((pool_freq, 1)) # Default: 4x1 output.
    flat = nn.Flatten()
    drop = nn.Dropout(dropout)
    linear = nn.Linear(128*pool_freq, 1)

    cnn_build = nn.Sequential(block_1, block_2, block_3, pooling, flat, drop, linear)
    return cnn_build


# Normalize CNN inputs (each Mel band):
def norma_cnn_ins(X, mean, std):
    normalized = (X.astype(np.float32) - mean) / std
    normalized_bands = torch.from_numpy(normalized[:,None])
    return normalized_bands


# Training/validation epoch for CNN:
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
                loss.backward() # compute gradients.
                optimizer.step() # use gradients to change params.

            loss_sum += loss.item() * len(y)

    mean_loss = loss_sum / len(loader.dataset)
    return mean_loss


# Fit CNN:
# data prep, early stopping, model init, optimization, checkpoint, return trained model.
def fit_cnn(X,labels,params):
    torch.manual_seed(params["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = np.asarray(X, dtype=np.float32)
    y = labels.to_numpy(dtype=np.float32)

    # Internal valid subset(15%):
    if params["early_stop"]:
        X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.15, stratify=y, random_state=SEED)
    else:
        X_train = X
        y_train = y

    mean = X_train.mean(axis=(0, 2), keepdims=True) # mean for each Mel freq band.
    std = X_train.std(axis=(0, 2), keepdims=True).clip(min=1e-6) # std for each Mel freq band.

    # Normalize CNN inputs (each Mel band):
    train_data = TensorDataset(norma_cnn_ins(X_train, mean, std), torch.from_numpy(y_train))
    # Batch loader for train:
    train_loader = DataLoader(train_data, batch_size=params["batch_size"], shuffle=True)

    # Construct internal valid subset only when early stop enabled:
    if params["early_stop"]:
        valid_data = TensorDataset(norma_cnn_ins(X_valid, mean, std), torch.from_numpy(y_valid))
        valid_loader = DataLoader(valid_data, batch_size=params["batch_size"], shuffle=False) # nn not updated => no shuffle.

    # Build CNN:
    model = build_cnn(params["dropout"],params.get("pool_freq",4)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss() # binary cross-entropy loss func w logits.

    # Init best valid loss as +inf:
    best_loss = np.inf
    # Init best epoch:
    best_epoch = 0
    history = []

    # Iter epochs:
    for epoch in range(1, params["epochs"]+1):
        # Training/validation epoch for CNN:
        train_loss = cnn_epoch(model,train_loader, loss_fn,device, optimizer)
        record = {"epoch": epoch, "train_loss": train_loss}

        # Perform internal valid subset only when early stop enabled:
        if params["early_stop"]:
            valid_loss = cnn_epoch(model,valid_loader, loss_fn,device)
            record["validation_loss"] = valid_loss

            # Store min loss:
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_epoch = epoch
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()} # dict for nn params&buffers. for each tensor: disconnect from auto differentiation graph, move to cpu memory, create copy.

        history.append(record)
        print(record)

        # Stop train if patience is reached:
        n_epochs_since_last_improvement = epoch - best_epoch
        if params["early_stop"] and n_epochs_since_last_improvement >= params["patience"]:
            break

    # Check if validation checkpoint was selected:
    if params["early_stop"]:
        if best_epoch == 0:
            raise ValueError("CNN fail!")
        else:
            model.load_state_dict(best_state)  # Restore best params.
    else:
        best_epoch = params["epochs"] # Train when early stop disabled.

    trained_classif = {
        "name": "cnn",
        "params": params.copy(),
        "model": model.cpu().eval(), # Move trained cnn to cpu && switch eval mode on.
        "mean": mean,
        "std": std,
        "best_epoch": best_epoch,
        "history": history
    }

    return trained_classif


# Gen CNN prediction scores (logits):
def cnn_pred_scores(model, X):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Batch loader:
    cnn_inputs = norma_cnn_ins(X,model["mean"], model["std"]) # Normalize new obs w saved train stats.
    loader = DataLoader(cnn_inputs, batch_size=model["params"]["batch_size"], shuffle=False) # preserve OG order => no shuffle.
    cnn = model["model"].to(device).eval() # Move cnn to device && switch eval mode on.

    with torch.no_grad():
        scores = np.concatenate([cnn(batch.to(device)).ravel().cpu().numpy() for batch in loader]) # Move input batch to device, flatten, move scores back to cpu, conv tensor to np arr.
    cnn.cpu() # Move CNN to cpu.

    return scores


# -----------------------------------------------------------------------------------------------------------------


# Fit 2-GMM:
def fit_gmm(X, labels, params):
    y = labels.to_numpy()

    # Fit scaler w sampled train frames:
    sampled_mfcc_frames = sample_mfcc_frames(X,params["n_frames"],params["seed"]).astype(np.float64) # 64-bit float for stats.
    sampled_mfcc_frames_w_frame_dims = sampled_mfcc_frames.reshape(-1,X.shape[2])
    scaler = StandardScaler().fit(sampled_mfcc_frames_w_frame_dims)

    gmms = []

    # 0 => 1st class GMM.
    # 1 => 2nd class GMM.
    for label in [0,1]:
        wav_belongs_to_class = y == label
        class_frames = sampled_mfcc_frames[wav_belongs_to_class].reshape(-1,X.shape[2])

        # Construct GMM:
        gmm = GaussianMixture(n_components=params["n_components"], covariance_type=params["covariance_type"], reg_covar=params["reg_covar"], max_iter=params["max_iter"], random_state=params["seed"])
        fitted_gmm = gmm.fit(scaler.transform(class_frames)) # Standardizes class frames.
        gmms.append(fitted_gmm)

    # Estimate prior prob of each class with class props in the trai WAV obs:
    label_occurrence_count = np.bincount(y,minlength=2)
    log_priors = np.log(label_occurrence_count/len(y))

    record = {
        "name": "2_gmm",
        "params": params.copy(),
        "gmms": gmms,
        "scaler": scaler,
        "log_priors": log_priors
    }
    return record


# 2-GMM prediction scores:
# Mean frame log-likelihood ratio && log prior ratio (one score per WAV).
def gmm_pred_scores(model, X):
    valid = np.isfinite(X).all(axis=2)  # Check all MFCC coeffs are finite.
    counts = valid.sum(axis=1) # Count valid frames per row.

    if counts.all():
        frames = model["scaler"].transform(X[valid].astype(np.float64)) # Use all valid frames.
        gmm_0, gmm_1 = model["gmms"]
        # log probability densities:
        gmm_0_ss = gmm_0.score_samples(frames)
        gmm_1_ss = gmm_1.score_samples(frames)
        frame_scores = gmm_1_ss - gmm_0_ss # pos => class 1, neg => class 0.
        wav_indices = np.nonzero(valid)[0]
        sum_weights = np.bincount(wav_indices,weights=frame_scores ,minlength=len(X))
        mean_scores = sum_weights / counts # legacy src.

        trim = model["params"].get("trim", 0.0)
        if trim:
            # Trim each WAV:
            wav_scores = np.split(frame_scores, np.cumsum(counts)[:-1])
            for i, scores in enumerate(wav_scores):
                n_trim = int(len(scores) * trim)
                if n_trim:
                    mean_scores[i] = np.sort(scores)[n_trim:-n_trim].mean()

        log_priors = model["log_priors"]
        gmm_scores = mean_scores + log_priors[1] - log_priors[0]
        return gmm_scores
