import numpy as np
from sklearn.linear_model import LogisticRegression
from itertools import combinations
from experiment_facil import SEED, split_obs

STEPS = 20


# Calibrate out of fold scores:
# Convert out of fold scores from diff classifiers into comparable probs.
def cross_fit_probs(scores, labels):
    X = scores.to_numpy().reshape(-1, 1) # columns.
    y = labels.to_numpy()
    n_obs = len(y)
    probabilities = np.empty(n_obs)
    split_labels = split_obs(labels)

    # Fit calibration model on train folds && predict refused folds:
    for train_index, valid_index in split_labels:
        X_train = X[train_index]
        y_train = y[train_index]
        X_valid = X[valid_index]

        calibration = LogisticRegression(random_state=SEED)
        calibration.fit(X_train, y_train)

        # Extract probs of positive class:
        valid_probabilities = calibration.predict_proba(X_valid)
        probabilities[valid_index] = valid_probabilities[:, 1]

    return probabilities


# Distribute weights among ensemble members recursively:
def distribute_recurs(total, n): # => Find every ordered tuple of n non-negative ints so that x1+x2+..+xn=total
    if n == 1:
        yield (total,)
    else:
        for i in range(total + 1):
            remaining_total = total - i
            remaining_members = n - 1

            for rest in distribute_recurs(remaining_total, remaining_members):
                weights = (i,) + rest
                yield weights


# Voting rights not equal:
def ensemble_weights(n_members, steps=STEPS):
    for ens_weights in distribute_recurs(steps, n_members):
        ens_weights = np.asarray(ens_weights, dtype=float)
        normalized_ens_weights = ens_weights / steps

        yield normalized_ens_weights


# Weighted ensemble probs:
def weighted_probs(probabilities, weights=None):
    probabilities = np.asarray(probabilities, dtype=float)
    n_members = len(probabilities)
    # Equal weights if none:
    if weights is None:
        weights = np.ones(n_members) / n_members

    weights = np.asarray(weights, dtype=float)
    # Weighted ensemble avg:
    ensemble_probs = np.average(probabilities,axis=0,weights=weights)
    return ensemble_probs


# Optimize ensemble weights w train out of fold probs:
def optim_weights(probabilities, labels, steps=STEPS):
    probabilities = np.asarray(probabilities, dtype=float)
    n_members = len(probabilities)
    y = np.asarray(labels)

    # Baseline ensemble(equal weights):
    equal_weights = np.ones(n_members) / n_members
    baseline_probs = weighted_probs(probabilities,equal_weights)
    baseline_predictions = baseline_probs > 0.5
    baseline_accuracy = (baseline_predictions == y).mean()

    # Init best:
    best_weights = equal_weights
    best_accuracy = baseline_accuracy
    best_distance = 0.0

    # Eval members to find best:
    weights = ensemble_weights(n_members, steps)

    for weight in weights:
        ensemble_probs = weighted_probs(probabilities,weight)
        predictions = ensemble_probs > 0.5
        accuracy = (predictions == y).mean()
        weight_difference = weights - equal_weights
        distance = np.sum(weight_difference ** 2) # squared euclidean.

        # Break ties:
        improved_accuracy = accuracy > best_accuracy
        tied_accuracy = accuracy == best_accuracy
        closer_weights = distance < best_distance
        if improved_accuracy or (tied_accuracy and closer_weights):
            best_accuracy = accuracy
            best_weights = weights
            best_distance = distance

    best_weights = best_weights.tolist()
    best_accuracy = float(best_accuracy)
    return best_weights,best_accuracy


# Recover fam from name:
def model_family(name):
    if name.endswith("_svm"):
        return "svm"
    else:
        return name


# Select pair based on combo out of fold accuracy:
def best_two_models_acc(runs, probabilities, labels):
    best = None
    n_models = len(runs)
    model_pairs = combinations(range(n_models), 2)

    # Out of fold probs:
    for i, j in model_pairs:
        pair_probabilities = [probabilities[i], probabilities[j]]
        # Optimize ensemble weights w train out of fold probs:
        weights,accuracy = optim_weights(pair_probabilities, labels)

        # Case accuracy ties:
        min_weight = min(weights)
        rank = (accuracy,min_weight)
        if best is None or rank > best[0]:
            pair_indices = (i, j)
            best = (rank, pair_indices, weights)

    best_rank = best[0]
    best_pair = best[1]
    best_weights = best[2]
    best_accuracy = float(best_rank[0])
    return best_pair, best_weights, best_accuracy