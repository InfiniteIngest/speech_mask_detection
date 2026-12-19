import pandas as pd
from classifiers import predict_model
from ensemble_facil import weighted_probs


def predict_bundle_probs(bundle, features, idx):
    models = bundle["members"]
    probabilities = []

    for i, member in enumerate(models):
        if type(features) is list:
            feature_matrices = features[i]
        else:
            feature_matrices = features
        X = feature_matrices[member["features"]]
        model = member["model"]
        calibration = member["calibration"]

        _, prediction_scores = predict_model(model, X, idx)
        prediction_scores = prediction_scores.to_numpy().reshape(-1, 1)
        calibrated_prediction_scores = calibration.predict_proba(prediction_scores)[:, 1]
        probabilities.append(calibrated_prediction_scores)

    scores = weighted_probs(probabilities, bundle.get("weights"))
    indexed_preds = pd.Series(scores, index=idx, name="score")

    return indexed_preds


def predict_bundle(bundle, features, idx):
    scores = predict_bundle_probs(bundle, features, idx)
    # mean > 0.5 -> 1 and mean <= 0.5 -> 0.
    predictions = (scores > 0.5).astype(int).rename("label")
    return predictions
