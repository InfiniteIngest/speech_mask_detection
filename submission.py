import argparse
import joblib
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
from metadata_processing import load_template, export_submission
from audio_processing import load_features, feature_settings
from classifiers import predict_model
from ensemble_facil import weighted_probs


def predict_bundle_probs(bundle, features, idx):
    models = bundle['members']
    probabilities = []

    for i, model in enumerate(models):
        if type(features) is list: # for mixed preprocessing settings.
            feature_matrices = features[i]
        else:
            feature_matrices = features
        X = feature_matrices[model["features"]]
        model = model["model"]

        _, prediction_scores = predict_model(model, X, idx) # Classification scores.
        prediction_scores = prediction_scores.to_numpy().reshape(-1,1) # Convert scores to 2d np arr.

        # Calibrate scores:
        calibration = model["calibration"]
        calibrated_prediction_scores = calibration.predict_proba(prediction_scores)[:,1]
        probabilities.append(calibrated_prediction_scores)

    scores = weighted_probs(probabilities,bundle.get("weights")) # Weighted mean(OG bundles have equal weights).
    indexed_preds = pd.Series(scores,index=idx,name="score") # Index preds by WAV file names.
    return indexed_preds


def predict_bundle(bundle, features, idx):
    scores = predict_bundle_probs(bundle, features, idx)
    # mean > 0.5 -> 1 and mean <= 0.5 -> 0.
    predictions = (scores > 0.5).astype(int).rename("label")
    return predictions


# Load each distinct feature representation once:
def load_bundle_features(bundle, data, cache, split="test"):
    configs = []
    members = bundle["members"]

    # Recover feature extraction && preprocessing settings:
    for member in members:
        config = member.get("preprocessing", bundle)
        settings = feature_settings(config)
        settings = settings | {"apply_rms_filter": config["apply_rms_filter"]}
        configs.append(settings)

    # Store loaded feature matrices:
    loaded = {}
    features = []

    for settings in configs:
        key = tuple(sorted(settings.items())) # hashable id for preprocess settings.

        if key not in loaded:
            include_frames = False
            # Det if a member with identical preprocess settings requires frame-level features:
            for j, member in enumerate(members):
                same_settings = configs[j] == settings
                requires_frames = member["features"] in ("log_mel", "mfcc_frames")

                if same_settings and requires_frames:
                    include_frames = True
                    break

            # Load feature matrices:
            matrices, _, _, _ = load_features(data,cache,split=split,include_frames=include_frames,**settings)
            loaded[key] = matrices # Cache feature matrices.

        # Recover feature matrices for curr member:
        member_features = loaded[key]
        features.append(member_features)

    # Recover obs indices:
    idx = features[0]["extended_summary"].index
    return features, idx



if __name__ == "__main__":
    with threadpool_limits(limits=1):
        parser = argparse.ArgumentParser()

        parser.add_argument("data", type=Path)
        parser.add_argument("model", type=Path)
        parser.add_argument("submission", type=Path)
        cache_dir = Path(__file__).resolve().parent / "artifacts/cache"
        parser.add_argument("--cache", type=Path, default=cache_dir)
        args = parser.parse_args()

        # Load bundle:
        bundle = joblib.load(args.model)
        # Load features (using the preprocessing settings of each member):
        feature_matrices, idx = load_bundle_features(bundle, args.data, args.cache)
        # Predict bundle:
        pred = predict_bundle(bundle, feature_matrices, idx)
        # Load template:
        template = load_template(args.data)
        # Export submission:
        submission = export_submission(pred, template, args.submission)

        print(f"{args.submission}: {len(submission)} predictions")