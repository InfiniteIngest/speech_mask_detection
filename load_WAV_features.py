from pathlib import Path
from audio_processing import load_features



if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent / "data"
    artifacts_dir = Path(data_dir).parent / "artifacts"
    output_dir = artifacts_dir / "cache"
    apply_rms_filter = True
    feature_matrices, labels, stats, config = load_features(data_dir=data_dir, output=output_dir, apply_rms_filter=apply_rms_filter)

    print({
        "mfcc_summary": feature_matrices["mfcc_summary"].shape,
        "extended_summary": feature_matrices["extended_summary"].shape
    })