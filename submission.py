import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
from metadata_processing import load_template, export_submission
from audio_processing import load_features
from classifiers import predict_model


def predict_bundle(bundle, features, idx):
    classifs = bundle['members'] # Get classifiers from bundle.
    probabilities = []

    for classifier in classifs:
        X = features[classifier["feature"]]
        model = classifier["model"]

        # Classification scores:
        _, prediction_scores = predict_model(model, X, idx)

        # Convert scores to 2d np arr:
        prediction_scores = prediction_scores.to_numpy().reshape(-1,1)
        # Calibrate scores:
        calibration = classifier["calibration"]
        calibrated_prediction_scores = calibration.predict_proba(prediction_scores)[:,1]
        probabilities.append(calibrated_prediction_scores)

    # Mean:
    mean_calibrated_prediction_score = np.mean(calibrated_prediction_scores, axis=0)

    # mean > 0.5 -> 1 and mean <= 0.5 -> 0.
    predictions = (mean_calibrated_prediction_score > 0.5).astype(int)

    # Index predictions by WAV file names:
    indexed_predictions = pd.Series(predictions, index=idx,name="label")
    return indexed_predictions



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

        include_frames = any(member["features"] in ("log_mel", "mfcc_frames") for member in bundle["members"])

        # Load features:
        feature_matrices, _, _, _ = load_features(args.data,args.cache,split="test",apply_rms_filter=bundle["apply_rms_filter"],include_frames=include_frames)

        # Predict bundle:
        pred = predict_bundle(bundle, feature_matrices, feature_matrices["extended_summary"].index)

        # Load template:
        template = load_template(args.data)

        # Export submission:
        submission = export_submission(pred,template,args.submission)

        print(f"{args.submission}: {len(submission)} predictions")