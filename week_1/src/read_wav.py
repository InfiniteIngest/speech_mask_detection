import numpy as np
import soundfile as sf


def read_wav(path):
    try:
        info = sf.info(path)
        audio, sample_rate = sf.read(path, dtype='float32', always_2d=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"An error occurred while decoding WAV: {path}") from exc

    if info.format != 'WAV' or sample_rate <= 0 or audio.size == 0:
        raise ValueError(f"Invalid WAV file: {path}")

    if not np.isfinite(audio).all():
        raise ValueError(f"Invalid WAV file: {path}")

    return audio.mean(axis=1), sample_rate