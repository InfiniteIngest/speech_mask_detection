import argparse
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
from time import perf_counter
from sklearn.linear_model import LogisticRegression
from metadata_processing import load_template, export_submission
from audio_processing import load_features, FEATURE_V, PREPROCESSING_V
from experiment_facil import SEED, split_obs, log_experiment, metrics_for_classification
from classifiers import basic_models, catboost_models, eval_model, fit_best, predict_model, model_params
from submission import predict_bundle

SUMMARY = "extended_summary"


# Mean cross-validation accuracy:
def mean_cross_valid_accuracy(run):
    fold_scores = run["config"]["fold_scores"]
    mean = float(np.mean(fold_scores))
    return mean


# Eval classifiers + their hyperparameter configs:
def evaluate_models(features, labels, config, output, models, ablation=True):
    # Stratified 3-fold:
    splits = split_obs(labels)
    # Store results:
    runs = []

    # Evaluate basic models:
    b_models = basic_models()

    for name, estimator, scale in b_models:
        if name not in models:
            continue

        run = eval_model(name, estimator, scale, features[SUMMARY], labels, splits, SUMMARY, config, output)
        runs.append(run)


    # Feature ablation:
    if runs and ablation:
        best = max(runs, key=mean_cross_valid_accuracy)
        feature_type = "mfcc_summary"
        best_name = best["config"]["model"]
        best_estimator = best["estimator"]
        best_scale = best["config"]["scale"]
        best_X = features[feature_type]
        run = eval_model(best_name, best_estimator, best_scale, best_X, labels, splits, feature_type, config, output)

        runs.append(run)

    # Determine which feature representation has the best accuracy:
    feature_type = SUMMARY
    if runs:
        best = max(runs, key=mean_cross_valid_accuracy)
        feature_type = best["config"]["features"]

    # Evaluate Catboost:
    if "catboost" in models:
        cb_models = catboost_models()

        for name, estimator, scale in cb_models:
            run = eval_model(name, estimator, scale, features[feature_type], labels, splits, feature_type, config, output)
            runs.append(run)

    return runs


# Select best 2 classifiers:
def best_two_models(runs):
    best_two_models = []
    used_model_families = set()

    # Sort experiments by accuracy mean cross-validation accuracy:
    sorted_runs = sorted(runs, key=mean_cross_valid_accuracy, reverse=True)

    for run in sorted_runs:
        name = run["config"]["model"]

        # Model family:
        if name.endswith("_svm"):
            family = "svm"
        else:
            family = name

        # Skip if model family was already tested:
        if family in used_model_families:
            continue
        best_two_models.append(run)
        used_model_families.add(family)

        # Only keep 2:
        if len(best_two_models) == 2:
            break


    return best_two_models


# Compare predictions of best 2 classifiers:
def compare_predictions(pred_1, pred_2, labels):
    # % obs different between the 2 classifiers:
    diff = (pred_1 != pred_2).mean()

    # Which obs were classified correctly:
    correct_1 = pred_1 == labels
    correct_2 = pred_2 == labels

    # % obs classified correctly by both classifiers:
    both_correct = (correct_1 & correct_2).mean()

    # % obs classified correctly at least 1 classifier:
    at_least_one_correct = (correct_1 | correct_2).mean()

    result = {
        "disagreement": diff,
        "both_correct": both_correct,
        "at_least_one_correct": at_least_one_correct
    }
    return result


# Evaluate the best 2 classifiers on validation DB:
def validate_models(best_two_models, train, y_train, valid, y_valid, valid_config, output):
    candidates = []

    for run in best_two_models:
        start = perf_counter()
        model = fit_best(run,train,y_train) # Retrain model.
        feature_type = run["config"]["features"] # Get features.

        # Prediction scores:
        _,prediction_scores = predict_model(model, valid[feature_type], y_valid.index)

        # Prediction score calibration:
        calibration = LogisticRegression(random_state=SEED)
        train_scores = run["scores"].to_numpy().reshape(-1, 1) # Reshape into 2d arr.

        calibration.fit(train_scores, y_train.to_numpy())
        # Calibrated prediction scores:
        valid_scores = prediction_scores.to_numpy().reshape(-1, 1)
        # Calibrated probabilities:
        probabilities = calibration.predict_proba(valid_scores)[:,1]
        # Predictions:
        predictions = (probabilities > 0.5).astype(int)
        pred = pd.Series(predictions, index=y_valid.index, name="label")
        calibrated_scores = pd.Series(probabilities, index=y_valid.index, name="score")

        # Store hyperparams of fitted classifiers:
        fitted_params = model_params(
            model.steps[-1][1]
            if run["config"]["scale"]
            else model
        )

        # Config for validating models:
        config = run["config"] | {
            "split_strategy": "validation",
            "validation_label_hash": valid_config.get("label_hash"),
            "fitted_params": fitted_params,
            "calibrated": True,
            "time_seconds": perf_counter() - start
        }

        # Save config:
        folder = log_experiment(output,config,y_valid,pred,calibrated_scores,model=model)
        # Save fitted probability calibrator:
        joblib.dump(calibration,folder / "calibration.joblib")

        # Metrics for classification:
        metrics = metrics_for_classification(y_valid, pred)

        # Store candidate:
        candidate = {
            "name": run["config"]["model"],
            "run": run,
            "model": model,
            "calibration": calibration,
            "probabilities": probabilities,
            "metrics": metrics,
            "folder": folder,
            "predictions": pred
        }
        candidates.append(candidate)

        print("Validation:")
        print(candidate["name"])
        print(metrics)
        print("--------------------------------")

    if len(candidates) < 2:
        return candidates

    # Equal-weight ensemble using calibrated probabilities.
    # Each one of the best 2 classifiers will contribute to the final prediction equally.
    member_probabilities = []

    for candidate in candidates:
        member_probabilities.append(candidate["probabilities"])

    # Average the probabilities:
    mean_probs = np.mean(member_probabilities, axis=0)
    scores = pd.Series(
        mean_probs,
        index=y_valid.index,
        name="score"
    )

    # Convert mean to binary:
    pred = (scores > 0.5).astype(int).rename("label")

    # Retrieve the names and corresponding weights of members:
    member_names = []
    weights = []

    for candidate in candidates:
        member_names.append(candidate["name"])
        weights.append(1 / len(candidates))

    # Config:
    config = valid_config | {
        "model": "ensemble",
        "features": "mixed",
        "split_strategy": "official_validation",
        "params": {
            "members": member_names,
            "weights": weights
        },
        "time_seconds": 0.0,
        "seed": SEED
    }

    # Save experiment:
    folder = log_experiment(output,config,y_valid,pred,scores)

    # Compute metrics for classification:
    metrics = metrics_for_classification(y_valid, pred)

    ensemble = {
        "name": "ensemble",
        "metrics": metrics,
        "folder": folder,
        "members": candidates.copy(),
        "predictions": pred
    }

    # Compare the predictions of the 2 best classifiers:
    comparison = {
        "models": member_names,

        # Compare the original out-of-fold predictions on the training dataset:
        "training_oof": compare_predictions(
            best_two_models[0]["predictions"],
            best_two_models[1]["predictions"],
            y_train
        ),
        # Compare the calibrated predictions on the official validation dataset:
        "official_validation": compare_predictions(
            candidates[0]["predictions"],
            candidates[1]["predictions"],
            y_valid
        )
    }
    comparison_path = Path(output) / "comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8"
    )

    print("Validation metrics:")
    print(metrics)
    print("--------------------------------")

    candidates.append(ensemble)
    return candidates


# Concat training and validation feature matrices:
def concatenate_features(train, valid):
    concatenated = {}

    for key in train:
        if type(train[key]) is pd.DataFrame:
            concatenated[key] = pd.concat([train[key], valid[key]], axis=0)
        else: # for log-Mel spectrograms && MFCC frames
            concatenated[key] = np.concatenate([train[key], valid[key]], axis=0)

    return concatenated


# Refit a selected classifier on training and validation data:
def refit_member(member, features, labels, splits, output):
    run = member["run"]
    config = run["config"]
    name = config["model"]
    estimator = run["estimator"]
    scale = config["scale"]
    feature_type = config["features"]

    # Generate new out-of-fold prediction scores:
    refit_run = eval_model(name,estimator,scale,features[feature_type],labels,splits,feature_type,config,output,split_strategy="refit_stratified_3_fold")

    # Fit new probability calibrator:
    calibration = LogisticRegression(random_state=SEED)
    scores = refit_run["scores"].to_numpy().reshape(-1, 1)
    calibration.fit(scores, labels.to_numpy())

    # Retrain the classifier on labeled obs:
    model = fit_best(refit_run, features, labels)

    return {
        "features": feature_type,
        "model": model,
        "calibration": calibration
    }


# Generate submission:
def gen_submissions(candidates, train, y_train, valid, y_valid, test, template, test_index, output, refit=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    # Rank 2 best candidates using original validation metrics:
    sorted_candidates = sorted(
        candidates,
        key=lambda candidate: candidate["metrics"]["accuracy"],
        reverse=True
    )
    selected = sorted_candidates[:2]

    # Combine training and validation data if refitting:
    refitted_models = {}

    if refit:
        combined_features = concatenate_features(train, valid)

        combined_labels = pd.concat(
            [y_train, y_valid],
            axis=0
        )

        if not combined_labels.index.is_unique:
            raise ValueError("Duplicate filenames in combined dataset!")

        # Identical CV splits for all refitted classifiers:
        splits = split_obs(combined_labels)

        refit_output = output / "refit_experiments"
        refit_output.mkdir(parents=True, exist_ok=True)

    # Store info abt the generated submissions:
    manifest = []

    for rank, candidate in enumerate(selected, start=1):

        if "members" in candidate:
            members = candidate["members"]
        else:
            members = [candidate]

        # Construct a list of fitted classifiers and their calibrators:
        member_models = []

        for member in members:

            feature_type = member["run"]["config"]["features"]

            if refit:

                # Identify the original CV experiment:
                run_id = member["run"]["folder"].name

                # Avoid refitting the same classifier multiple times:
                if run_id not in refitted_models:

                    refitted_models[run_id] = refit_member(
                        member,
                        combined_features,
                        combined_labels,
                        splits,
                        refit_output
                    )

                member_model = refitted_models[run_id]

            else:

                member_model = {
                    "features": feature_type,
                    "model": member["model"],
                    "calibration": member["calibration"]
                }

            member_models.append(member_model)

        # Construct model bundle:
        bundle = {
            "members": member_models,
            "feature_version": FEATURE_V,
            "preprocess_version": PREPROCESSING_V,
            "apply_rms_filter": members[0]["run"]["config"]["apply_rms_filter"]
        }

        # Generate test predictions:
        pred = predict_bundle(bundle, test, test_index)

        # Export predictions in Kaggle format:
        path = output / f"submission_{rank}.csv"
        submission = export_submission(pred, template, path)

        # Save fitted classifiers, calibrators and preprocessing config:
        model_path = path.with_suffix(".joblib")
        joblib.dump(bundle, model_path)

        # Store submission performance:
        record = {
            "file": path.name,
            "model": candidate["name"],
            "validation_run": candidate["folder"].name,
            "validation_metrics": candidate["metrics"],
            "refit_train_and_validation": refit,
            "training_samples": (
                len(combined_labels) if refit else len(y_train)
            )
        }

        manifest.append(record)

        print(f"Saved {path}: {len(submission)} predictions")

    # Save submission manifest:
    manifest_path = output / "manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )


def run_experiment(data, output, models, evaluator, apply_rms_filter=True, include_frames=False, refit=False, **eval_kwargs):
    # Init output dirs:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    experiments_output = output / "experiments"
    experiments_output.mkdir(parents=True, exist_ok=True)

    # Identical preprocessing settings:
    kwargs = {
        "output": output / "cache",
        "apply_rms_filter": apply_rms_filter,
        "include_frames": include_frames
    }

    # Load training obs:
    train, y_train, stats, config = load_features(data, split="train", **kwargs)
    # Save statis:
    stats.to_csv(output / "train_audio_stats.csv")

    # Cross-validation && hyperparameter eval:
    runs = evaluator(train, y_train, config, experiments_output, models,**eval_kwargs)
    # Summary of the cross-validation experiments:
    records = []
    for run in runs:
        config = run["config"]
        fold_scores = config["fold_scores"]
        record = {
            "run_id": run["folder"].name,
            "model": config["model"],
            "features": config["features"],
            "params": json.dumps(config["params"]),
            "cv_mean": float(np.mean(fold_scores)),
            "cv_std": float(np.std(fold_scores))
        }
        records.append(record)

    summary = pd.DataFrame(records)

    # Rank experiments according to mean cross-valid accuracy:
    summary = summary.sort_values("cv_mean", ascending=False)
    summary.to_csv(output / "cv_results.csv", index=False)

    # Select best 2 classifiers (using training cross-valid results):
    best_two = best_two_models(runs)
    # Evaluate best 2 classifiers on validation dataset:
    valid, y_valid, valid_stats, valid_config = load_features(data, split="validation", **kwargs)
    candidates = validate_models(best_two, train, y_train, valid, y_valid, valid_config, experiments_output)
    # Save validation predictions:
    diagnostics = valid_stats.assign(label=y_valid)

    for candidate in candidates:
        name = candidate["name"]
        predictions = candidate["predictions"]
        diagnostics[name] = predictions
        # Check if each observation was classified correctly:
        diagnostics[name + "_correct"] = predictions == y_valid

    diagnostics.to_csv(output / "validation_audio_errors.csv")

    # Generate predictions:
    test, _, _, _ = load_features(data, split="test", **kwargs)
    test_index = test[SUMMARY].index  # Get filenames of test obs.
    template = load_template(data)  # Load submission template.

    # Generate submissions with best 2:
    submissions_dir = output / "submissions"
    gen_submissions(candidates, train, y_train, valid, y_valid, test, template, test_index, submissions_dir,refit=refit)



if __name__ == "__main__":
    with threadpool_limits(limits=1):
        parser = argparse.ArgumentParser()

        parser.add_argument("data", type=Path)
        artifacts_dir = Path(__file__).resolve().parent / "artifacts" / "experiment_1"
        parser.add_argument("--output", type=Path, default=artifacts_dir)
        parser.add_argument("--models",nargs="+",choices=["knn", "linear_svm", "rbf_svm", "catboost"],default=["knn", "linear_svm", "rbf_svm", "catboost"])
        parser.add_argument("--no-rms-filter", action="store_true")
        parser.add_argument("--no-ablation", action="store_true")
        parser.add_argument("--refit", action="store_true")
        args = parser.parse_args()

        run_experiment(args.data, args.output, args.models, evaluate_models, apply_rms_filter=not args.no_rms_filter, refit=args.refit, ablation=not args.no_ablation)