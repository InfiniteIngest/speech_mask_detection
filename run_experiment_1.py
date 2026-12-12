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
from audio_processing import load_features, add_feat_args, feat_args, feature_settings, feature_config
from experiment_facil import SEED, split_obs, log_experiment, metrics_for_classification
from classifiers import basic_models, catboost_models, eval_model, fit_best, predict_model, model_params
from submission import predict_bundle
from ensemble_facil import cross_fit_probs, weighted_probs, best_two_models, model_family

SUMMARY = "extended_summary"


# Mean cross-validation accuracy:
def mean_cross_valid_accuracy(run):
    fold_scores = run["config"]["fold_scores"]
    mean = float(np.mean(fold_scores))
    return mean


# Eval models + their hyperparameter configs:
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

    # Evaluate Catboost:
    if "catboost" in models:
        cb_models = catboost_models()

        if ablation:
            feature_types = [SUMMARY, "mfcc_summary"]
        else:
            feature_types = [SUMMARY]

        for feature_type in feature_types:
            for name, estimator, scale in cb_models:
                run = eval_model(name, estimator, scale, features[feature_type], labels, splits, feature_type, config, output)
                runs.append(run)

    return runs


# Select best models:
def best_models(runs):
    selected = []
    used_model_families = set() # Prevent dupes.
    sorted_runs = sorted(runs, key=mean_cross_valid_accuracy, reverse=True)

    for sorted_run in sorted_runs:
        family = model_family(sorted_run["config"]["model"])
        if family not in used_model_families:
            selected.append(sorted_run)
            used_model_families.add(family)

    return selected


# Compare predictions of best 2 models:
def compare_preds(pred_1, pred_2, labels):
    diff = (pred_1 != pred_2).mean()
    correct_1 = pred_1 == labels
    correct_2 = pred_2 == labels
    both_correct = (correct_1 & correct_2).mean()
    at_least_one_correct = (correct_1 | correct_2).mean()

    result = {
        "disagreement": diff,
        "both_correct": both_correct,
        "at_least_one_correct": at_least_one_correct
    }
    return result


# Evaluate best 2 models on validation DB:
def validate_models(selected_models, train, y_train, valid, y_valid, valid_config, output):
    candidates = []

    for run in selected_models:
        start = perf_counter()
        model = fit_best(run,train,y_train) # Retrain model.
        feature_type = run["config"]["features"] # Get features.

        _,prediction_scores = predict_model(model, valid[feature_type], y_valid.index) # Pred scores.
        calibration = LogisticRegression(random_state=SEED) # Pred score calibration.
        train_scores = run["scores"].to_numpy().reshape(-1, 1)

        calibration.fit(train_scores, y_train.to_numpy())
        valid_scores = prediction_scores.to_numpy().reshape(-1, 1) # Calibrated pred scores.
        probabilities = calibration.predict_proba(valid_scores)[:,1] # Calibrated probabilities.
        predictions = (probabilities > 0.5).astype(int)
        pred = pd.Series(predictions, index=y_valid.index, name="label")
        calibrated_scores = pd.Series(probabilities, index=y_valid.index, name="score")

        # Store hyperparams of fitted models:
        if run["config"]["scale"]:
            fitted_params = model_params(model.steps[-1][1])
        else:
            fitted_params = model_params(model)

        # Config for validating models:
        config = run["config"] | {
            "split_strategy": "validation",
            "validation_label_hash": valid_config.get("label_hash"),
            "fitted_params": fitted_params,
            "calibrated": True,
            "cv_run": run["folder"].name,
            "time_seconds": perf_counter() - start
        }

        # Save config:
        folder = log_experiment(output,config,y_valid,pred,calibrated_scores,model=model)
        # Save fitted probab calibrator:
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

    # Select best 2 models && weights from cross-fit probs:
    start = perf_counter()
    out_of_fold_probs = [cross_fit_probs(selected_model["scores"],y_train) for selected_model in selected_models]
    pair, weights, out_of_fold_acc = best_two_models(selected_models, out_of_fold_probs, y_train)
    members = [candidates[i] for i in pair]
    member_names = [member["name"] for member in members]
    member_probs = [member["probabilities"] for member in members]
    mean_probs = weighted_probs(member_probs, weights)
    scores = pd.Series(mean_probs, index=y_valid.index, name="score")
    pred = (scores > 0.5).astype(int).rename("label")

    # Config:
    config = valid_config | {
        "model": "ensemble",
        "features": "mixed",
        "split_strategy": "official_validation",
        "params": {
            "members": member_names,
            "weights": weights,
            "out_of_fold_accuracy": out_of_fold_acc,
            "validation_runs": [member["folder"].name for member in members]
        },
        "seed": SEED,
        "time_seconds": perf_counter() - start
    }

    # Save experiment:
    folder = log_experiment(output,config,y_valid,pred,scores)

    metrics = metrics_for_classification(y_valid, pred)
    ensemble = {
        "name": "ensemble",
        "metrics": metrics,
        "folder": folder,
        "members": members,
        "weights": weights,
        "predictions": pred
    }

    # Compare preds of 2 best models:
    comparison = {
        "models": member_names,
        "weights": weights,
        "out_of_fold_accuracy": out_of_fold_acc,
        # Compare OG out of fold preds to train data:
        "train_out_of_fold": compare_preds(
            selected_models[pair[0]]["predictions"],
            selected_models[pair[1]]["predictions"],
            y_train
        ),
        # Compare calibrated preds to valid data:
        "official_validation": compare_preds(
            members[0]["predictions"],
            members[1]["predictions"],
            y_valid
        )
    }
    comparison_path = Path(output) / "comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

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
        else: # for log-Mel spectrograms && MFCC frames.
            concatenated[key] = np.concatenate([train[key], valid[key]], axis=0)

    return concatenated


# Refit a selected models on train and valid data:
def refit_member(member, features, labels, splits, output):
    run = member["run"]
    config = run["config"]
    name = config["model"]
    estimator = run["estimator"]
    scale = config["scale"]
    feature_type = config["features"]

    # Gen new out of fold pred scores:
    refit_run = eval_model(name,estimator,scale,features[feature_type],labels,splits,feature_type,config,output,split_strategy="refit_stratified_3_fold")

    # Fit new probability calibrator:
    calibration = LogisticRegression(random_state=SEED)
    scores = refit_run["scores"].to_numpy().reshape(-1, 1)
    calibration.fit(scores, labels.to_numpy())

    # Retrain models on labeled obs:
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

    # Rank 2 best candidates w OG valid metrics:
    sorted_candidates = sorted(
        candidates,
        key=lambda candidate: candidate["metrics"]["accuracy"],
        reverse=True
    )
    selected = sorted_candidates[:2]

    # Combine train && valid data if refit:
    refitted_models = {}
    if refit:
        combined_features = concatenate_features(train, valid)
        combined_labels = pd.concat([y_train, y_valid],axis=0)
        splits = split_obs(combined_labels) # Identical CV splits for refitted models.

        refit_output = output / "refit_experiments"
        refit_output.mkdir(parents=True, exist_ok=True)

    # Store info abt the generated subs:
    manifest = []
    for rank, candidate in enumerate(selected, start=1):
        if "members" in candidate:
            members = candidate["members"]
        else:
            members = [candidate]

        # List fitted models+their calibrators:
        member_models = []
        for member in members:
            feature_type = member["run"]["config"]["features"]

            if refit:
                run_id = member["run"]["folder"].name # OG cross-valid.

                if run_id not in refitted_models: # No refit more than once.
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

        # Model bundle:
        bundle = {
            "members": member_models,
            **feature_config(**feature_settings(members[0]["run"]["config"])),
            "weights": candidate.get("weights", [1 / len(members)] * len(members)), # Voting rights are equal.
            "apply_rms_filter": members[0]["run"]["config"]["apply_rms_filter"]
        }

        pred = predict_bundle(bundle, test, test_index) # Gen test preds.
        # Export preds:
        path = output / f"submission_{rank}.csv"
        submission = export_submission(pred, template, path)

        # Save fitted models, calibrators and preprocess config:
        model_path = path.with_suffix(".joblib")
        joblib.dump(bundle, model_path)

        # Store submission performance:
        record = {
            "file": path.name,
            "model": candidate["name"],
            "validation_run": candidate["folder"].name,
            "validation_metrics": candidate["metrics"],
            "weights": bundle["weights"],
            "refit_train_and_validation": refit,
            "training_samples": (len(combined_labels) if refit else len(y_train))
        }

        manifest.append(record)

        print(f"Saved {path}: {len(submission)} predictions")

    # Save submission manifest:
    manifest_path = output / "manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )


def run_experiment(data, output, models, evaluator, apply_rms_filter=True, include_frames=False, refit=False, feature_kwargs=None, cache=None, **eval_kwargs):
    # Init output dirs:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    experiments_output = output / "experiments"
    experiments_output.mkdir(parents=True, exist_ok=True)

    # Identical preprocessing settings:
    kwargs = {
        "output": Path(cache) if cache is not None else output / "cache",
        "apply_rms_filter": apply_rms_filter,
        "include_frames": include_frames,
        **(feature_kwargs or {})
    }

    # Load train obs:
    train, y_train, stats, config = load_features(data, split="train", **kwargs)
    # Save statis:
    stats.to_csv(output / "train_audio_stats.csv")

    # Cross-validation && hyperparameter eval:
    runs = evaluator(train, y_train, config, experiments_output, models,**eval_kwargs)
    # Summary cross-validation experiments:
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

    selected_models = best_models(runs) # Keep one config per each family => cross-experiment comparison.
    # Evaluate selected models on valid data:
    valid, y_valid, valid_stats, valid_config = load_features(data, split="validation", **kwargs)
    candidates = validate_models(selected_models, train, y_train, valid, y_valid, valid_config, experiments_output)
    diagnostics = valid_stats.assign(label=y_valid) # Save valid preds.

    for candidate in candidates:
        name = candidate["name"]
        predictions = candidate["predictions"]
        diagnostics[name] = predictions
        # Check if each obs was classified correct:
        diagnostics[name + "_correct"] = predictions == y_valid
    diagnostics.to_csv(output / "validation_audio_errors.csv")

    # Generate preds:
    test, _, _, _ = load_features(data, split="test", **kwargs)
    test_index = test[SUMMARY].index  # Get filenames of test obs.
    template = load_template(data)  # Load submission template.

    # Gen submissions w best 2:
    submissions_dir = output / "submissions"
    gen_submissions(candidates, train, y_train, valid, y_valid, test, template, test_index, submissions_dir,refit=refit)



if __name__ == "__main__":
    with threadpool_limits(limits=1):
        parser = argparse.ArgumentParser()

        parser.add_argument("data", type=Path)
        artifacts_dir = Path(__file__).resolve().parent / "artifacts" / "experiment_1"
        parser.add_argument("--output", type=Path, default=artifacts_dir)
        parser.add_argument("--cache", type=Path)
        parser.add_argument("--models",nargs="+",choices=["knn", "linear_svm", "rbf_svm", "catboost"],default=["knn", "linear_svm", "rbf_svm", "catboost"])
        parser.add_argument("--no-rms-filter", action="store_true")
        parser.add_argument("--no-ablation", action="store_true")
        parser.add_argument("--refit", action="store_true")
        add_feat_args(parser)
        args = parser.parse_args()

        run_experiment(args.data, args.output, args.models, evaluate_models, apply_rms_filter=not args.no_rms_filter, refit=args.refit, ablation=not args.no_ablation, feature_kwargs=feat_args(args), cache=args.cache)