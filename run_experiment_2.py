import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits
import torch
from audio_processing import add_feat_args, feat_args
from experiment_facil import SEED, split_obs
from classifiers import cnn_models, gmm_models, eval_model
from run_experiment_1 import run_experiment


# Eval CNN && 2-GMM && their hyperparameter configs:
def evaluate_models(features, labels, config, output, models, cnn_seed=SEED, cnn_pool_freqs=(4,8)):
    # Stratified 3-fold:
    splits = split_obs(labels)
    # Store results:
    runs = []

    if "cnn" in models:
        cnn = cnn_models(seed=cnn_seed,pool_freqs=cnn_pool_freqs)
        for name, estimator, scale in cnn:
            feature_type = "log_mel"
            run = eval_model(name, estimator, scale, features[feature_type], labels, splits, feature_type, config, output)
            runs.append(run)

    if "2_gmm" in models:
        gmm = gmm_models()
        for name, estimator, scale in gmm:
            feature_type = "mfcc_frames"
            run = eval_model(name, estimator, scale, features[feature_type], labels, splits, feature_type, config, output)
            runs.append(run)

    return runs



if __name__ == "__main__":
    with threadpool_limits(limits=1):
        parser = argparse.ArgumentParser()

        parser.add_argument("data", type=Path)
        artifacts_dir = Path(__file__).resolve().parent / "artifacts" / "experiment_2"
        parser.add_argument("--output", type=Path, default=artifacts_dir)
        parser.add_argument("--cache", type=Path)
        parser.add_argument("--models", nargs="+", choices=["cnn","2_gmm"], default=["cnn","2_gmm"])
        parser.add_argument("--no-rms-filter", action="store_true")
        parser.add_argument("--refit", action="store_true")
        parser.add_argument("--cnn-seed", type=int, default=SEED)
        parser.add_argument("--cnn-pool-freqs", nargs="+", type=int, choices=[4, 8], default=[4, 8])
        add_feat_args(parser)
        args = parser.parse_args()

        # Limit torch cpu threads:
        if "cnn" in args.models:
            torch.set_num_threads(3)

        run_experiment(args.data, args.output, args.models, evaluate_models, apply_rms_filter=not args.no_rms_filter, include_frames=True, refit=args.refit, cnn_seed=args.cnn_seed, cnn_pool_freqs=args.cnn_pool_freqs, feature_kwargs=feat_args(args), cache=args.cache)
