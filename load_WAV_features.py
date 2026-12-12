import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits
from audio_processing import load_features, add_feat_args, feat_args



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    data_dir = Path(__file__).resolve().parent / "data"
    parser.add_argument("data", type=Path, nargs="?" ,default=data_dir)
    artifacts_dir = Path(data_dir).parent / "artifacts"
    output_dir = artifacts_dir / "cache"
    parser.add_argument("--output", type=Path, default=output_dir)
    parser.add_argument("--include-frames", action="store_true")
    parser.add_argument("--no-rms-filter", action="store_true")
    add_feat_args(parser)
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        for split in ["train", "validation", "test"]:
            feature_matrices, labels, stats, config = load_features(args.data, args.output, split=split, include_frames=args.include_frames, apply_rms_filter=not args.no_rms_filter, **feat_args(args))

            print(split)
            for name, vals in feature_matrices.items():
                print(f"{name} : {vals.shape}")