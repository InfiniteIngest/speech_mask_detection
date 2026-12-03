import numpy as np
import pandas as pd
from pathlib import Path

from audio_processing import read_audio, read_audio_mono


def audio_audit(data_dir, no_mono=True):
    # Get all WAV paths from data directory.
    paths = sorted(Path(data_dir).rglob('*.wav'))

    records = []

    for path in paths:
        if no_mono:
            y, sr = read_audio(path)
        else:
            y, sr = read_audio_mono(path)

        n_samples = y.shape[-1] # Number of audio samples.
        n_channels = 1 if y.ndim == 1 else y.shape[0] # Number of audio channels (if mono librosa outputs nothing).

        window = round(sr * 0.025)
        window_hop = round(sr * 0.01)

        # I chose FFT instead of DFT bc speech-mask detection seems easier to identify using freq rather than time.
        # FFT with input length == a power of 2 bc the big computation will be divided into smaller ones.

        # Fast Fourier Transform => Number of samples used as input for each FFT:
        n_fft = int(2 ** np.ceil(np.log2(window))) # Smallest power of 2 greater than or equal to the window length.

        records.append({
            "sample_rate": sr,
            "n_channels": n_channels,
            "n_samples": n_samples,
            "duration": n_samples / sr,
            "window_length": window,
            "hop_length": window_hop,
            "fft_size": n_fft,
            "frequency_slots": n_fft // 2 + 1,
            "frames": 1 + (n_samples - n_fft) // window_hop
        })

    df = pd.DataFrame(records, index=paths)

    # Save audit:
    artifacts_dir = Path(data_dir).parent / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if no_mono:
        f_name = "audio_audit_no_mono.csv"
    else:
        f_name = "audio_audit.csv"

    df.to_csv(artifacts_dir / f_name, index=False)

    # Print WAV paths:
    print("All WAV files in data directory:")
    print(paths)
    print("\n------------------------------------------\n")

    # Print audit:
    print(f"Nr. of WAV files: {len(df)}")
    for col in df.columns:
        print(df[col].value_counts().to_string())

    return df



if __name__ == "__main__":
    no_mono = False
    df = audio_audit("data", no_mono=no_mono)