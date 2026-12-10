import hashlib
import json
import pandas as pd
import numpy as np
import librosa
from pathlib import Path
from metadata_processing import load_metadata, require


def read_audio(path):
    # sr=None => librosa won't resample audio to its default sr.
    # mono=False => keep OG audio channels.
    y, sr = librosa.load(path, sr=None, mono=False, dtype=np.float32)
    return y, sr

def read_audio_mono(path):
    # mono=True => audio channels will be averaged into one.
    y, sr = librosa.load(path, sr=None, mono=True)
    return y, sr


def mono_and_optionally_resample_audio(y, sr, target_sr=None):
    # Convert to mono => audio channels will be averaged.
    y = librosa.to_mono(y)

    # Resample to whatever sr I want (but it's optional).
    if target_sr and sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return y, sr


# Audio audit (run audio_audit.py to see results for yourself):
# Nr. of WAV files: 12000
# sample_rate
# 16000    12000
# n_channels
# 1    12000
# n_samples
# 16000    12000
# duration
# 1.0    12000
# window_length
# 400    12000
# hop_length
# 160    12000
# fft_size
# 512    12000
# frequency_slots
# 257    12000
# frames
# 97    12000


def frequency_analysis(y, sr):
    # 25ms window; 10ms hop window; smallest power of 2 greater than or equal to the window length FFT
    # (check audio_audit.py for more details)
    window = round(sr * 0.025)
    window_hop = round(sr * 0.01)
    n_fft = int(2 ** np.ceil(np.log2(window)))

    # Short-Time Fourier Transform(STFT) => analyze how a signal's frequency and phase content change over time
    # by splitting the signal into short, overlapping segments and taking the Fourier transform of each segment.
    # (librosa outputs a matrix of complex numbers)
    complex_stft = librosa.stft(y, n_fft=n_fft, win_length=window, hop_length=window_hop, center=False)
    # center=False bc I don't want librosa to pad the original audio signal at its boundaries before extracting frames.

    # Magnitude spectrogram => measure strength of freqs.
    magnitude_spectrogram = np.abs(complex_stft)
    # Power spectrogram => squared strength of freqs.
    power_spectrogram = magnitude_spectrogram ** 2

    # Frame RMS(Root Mean Square) => measure amplitude (signal strength) in short windows => detect silence+low energy.
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=window_hop, center=False)[0]

    # FFT freqs => map freq slots to physical freqs:
    #   - The power spectrogram contains freq slots indexed by ints.
    #   - But the slot index doesn't correspond to the physical freq in Hertz.
    #     => So I gotta map them.
    fft_frequencies = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    return n_fft, magnitude_spectrogram, power_spectrogram, rms, fft_frequencies


# Frame RMS detects silence+low energy => I'll use it to implement a filter that can be turned ON/OFF for experiments.

# (I can't use librosa.effects.trim() bc it only removes silence at beginning and end of WAVs;
#  I can't use librosa.effects.split() bc it doesn't return bool.)

# This filter removes frames at least 40 dB (default) below the max RMS amplitude throughout the whole WAV.
# Default relative amplitude threshold floor = max(RMS) * 10^(-40/20).
# Default absolute amplitude threshold floor = 10^(-8).
def rms_filter(rms, rel_threshold_floor=40, abs_threshold_floor=1e-8):
    peak = float(rms.max())
    threshold = max(peak * 10 ** (-rel_threshold_floor / 20), abs_threshold_floor)
    return rms > threshold


# Apply rms_filter:
def keep_frames(rms, apply_rms_filter):
    # Keep all frames (in case rms_filter=False)
    keep = np.ones(rms.size, dtype=bool)

    if apply_rms_filter:
        keep = rms_filter(rms=rms)

        # No discarding WAVs if all frames fall below the threshold:
        if not keep.any():
            keep = np.ones(rms.size, dtype=bool)

    return keep


# -----------------------------------------------------------------------------------------------------------------


# From audio audit: sr=16000 Hz, n_fft=512 => freq resolution= 16000/512 = 31.25 Hz.
# Nyquist frequency = sr/2 = 8000 Hz (Nyquist–Shannon sampling th).
# Each FFT slot corresponds to a k*31.25 Hz where k in {0, 1, ... 256} (=> 0-8000 Hz).

BANDS = (0, 1000, 2000, 4000, 6000, 8000) # 5 non-overlapping freq bands.

# B0: [0, 1000) => slots 0-31
# B1: [1000, 2000) => slots 32-63
# B2: [2000, 4000) => slots 64-127
# B3: [4000, 6000) => slots 128-191
# B4: [6000, 8000] => slots 192-256


def extract_band_energy(power_spectrogram, fft_frequencies):
    # Sum energy in 5 non-overlapping freq bands (last band includes Nyquist frequency = sr/2):

    # np.digitize() => identify the interval to which each freq belongs.
    # np.clip() bc I want 8000 Hz to still be in B4.
    band_index = np.clip(np.digitize(fft_frequencies, bins=BANDS) - 1, 0, len(BANDS) - 2)
    band_matrix = np.arange(len(BANDS) - 1)[:, None] == band_index

    energy = band_matrix @ power_spectrogram  # Matrix multiplication with the power spectrogram.
    return energy


def extract_band_ratios(energy):
    eps = 1e-12 # 10^(-12) to prevent div by 0

    # Energy ratios relative to first freq band (=> B1/B0, B2/B0, B3/B0, B4/B0)
    ratios = 10 * np.log10((energy[1:] + eps) / (energy[:1] + eps))
    return ratios


def extract_mel_features(power_spectrogram, sr, n_fft):
    # Mel spectrogram (64 mel freq bands):
    mel = librosa.feature.melspectrogram(S=power_spectrogram, sr=sr, n_fft=n_fft, n_mels=64, fmax=sr / 2)
    # log-Mel spectrogram:
    log_mel = librosa.power_to_db(mel, ref=1.0, top_db=None)
    return mel, log_mel


def summarize(values):
    # Mean, std dev, 10th & 90th percentiles.
    return np.column_stack((
        values.mean(axis=1),
        values.std(axis=1),
        np.percentile(values, [10, 90], axis=1).T
    )).ravel()


def extract_features(y, sr=16000, apply_rms_filter=True):
    n_fft, magnitude_spectrogram, power_spectrogram, rms, fft_frequencies = frequency_analysis(y, sr)
    keep = keep_frames(rms=rms, apply_rms_filter=apply_rms_filter)

    # Extract Mel spectrogram && log-Mel spectrogram:
    mel, log_mel = extract_mel_features(power_spectrogram, sr, n_fft)

    # MFCC (20 coefs; 20 is librosa default):
    mfcc = librosa.feature.mfcc(S=log_mel, sr=sr, n_mfcc=20)
    # TODO: Try other n_mfcc.

    # Extract band energy:
    energy = extract_band_energy(power_spectrogram, fft_frequencies)

    # Extract band ratios:
    ratios = extract_band_ratios(energy)

    # Combine ratios with additional spectral descriptors (centroid, rolloff, flatness):
    additional_descriptors = np.vstack((
        ratios,
        librosa.feature.spectral_centroid(S=magnitude_spectrogram, freq=fft_frequencies),
        librosa.feature.spectral_rolloff(S=magnitude_spectrogram, freq=fft_frequencies),
        librosa.feature.spectral_flatness(S=power_spectrogram, power=1.0)
    ))

    # Summary:
    mfcc_summary = summarize(mfcc[:, keep])

    # Extended summary:
    additional_descriptors_summary = summarize(additional_descriptors[:, keep])
    extended_summary = np.concatenate((mfcc_summary, additional_descriptors_summary))

    extracted_features = {
        "mfcc_summary": mfcc_summary,
        "extended_summary": extended_summary,
        "log_mel": log_mel,
        "mfcc_frames": mfcc[:, keep],
        "rms_filter": keep,
        "rms": rms
    }

    return extracted_features


def extract_features_from_file(path, apply_rms_filter=True):
    y, sr = read_audio(path)
    y, sr = mono_and_optionally_resample_audio(y, sr)
    return extract_features(y, sr, apply_rms_filter=apply_rms_filter)


def create_feature_matrix(metadata, ftype="extended_summary", apply_rms_filter=True):
    matrix = np.stack([extract_features_from_file(path, apply_rms_filter=apply_rms_filter)[ftype] for path in metadata.path])
    df = pd.DataFrame(matrix, index=metadata.name)
    return df


# TODO: Try ref=np.max (max power in curr WAV)
def conv_power_to_db(power, ref=1.0):
    return librosa.power_to_db(power, ref=ref, top_db=None)


# -----------------------------------------------------------------------------------------------------------------


# Map each STFT frame index to its physical time (in seconds):
def frame_times(power_spectrogram, sr, n_fft):
    window_hop = round(sr * 0.01)
    frame_indices = np.arange(power_spectrogram.shape[1]) # [0, 1, .... 96] (97 frames total from audio audit)
    starting_sample_indices = frame_indices * window_hop # [0, 160, .... ]
    center_sample_indices = starting_sample_indices + n_fft / 2 # [256, 416, ... ]
    center_sample_indices_secs = center_sample_indices / sr # [0.016, 0.026, ... ]
    return center_sample_indices_secs


# -----------------------------------------------------------------------------------------------------------------


# Configuration:
FEATURE_V = "MFCC20-Mel64-V1"
PREPROCESSING_V = "RMS40" # relative -40 dB RMS threshold


def load_features(data_dir, output, apply_rms_filter=True, split="train", include_frames=False):
    metadata = load_metadata(data_dir, split)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    config = {
        "feature_version": FEATURE_V,
        "preprocess_version": PREPROCESSING_V,
        "apply_rms_filter": apply_rms_filter
    }
    cache = output / f"{split}_{FEATURE_V}_{PREPROCESSING_V}_{apply_rms_filter}_{include_frames}.npz"

    if not cache.exists():
        rows = []
        stats = []
        mel_rows = []
        mfcc_rows = []
        metadata_rows = metadata.itertuples(index=False)

        for row in metadata_rows:
            y, sr = read_audio(row.path)
            features = extract_features(y, sr, apply_rms_filter=apply_rms_filter)
            rows.append(features['extended_summary'])

            wav_duration = y.size / sr
            ms_amplitude = np.mean(y**2) # mean squared
            rms_amplitude = np.sqrt(ms_amplitude) # root mean squared
            rejection_prop = 1-features["rms_filter"].mean()
            stats.append([wav_duration, rms_amplitude, rejection_prop])

            if include_frames:
                mel_rows.append(features['log_mel'].astype(np.float32))
                frames = np.full((97,20), np.nan, dtype=np.float32)
                frames[features["rms_filter"]] = features["mfcc_frames"].T
                mfcc_rows.append(frames)

        arrs ={
            "names": metadata.name.to_numpy(dtype=str),
            "extended": np.stack(rows),
            "stats": np.stack(stats)
        }
        if include_frames:
            arrs.update(log_mel=np.stack(mel_rows), mfcc_frames=np.stack(mfcc_rows))

        # Save feature cache:
        temporary = cache.with_suffix(".tmp.npz")
        np.savez(temporary, **arrs)
        temporary.replace(cache)
        # Save config:
        cache.with_suffix('.json').write_text(json.dumps(config, indent=2), encoding='utf8')

    # Load cache:
    with np.load(cache) as npz:
        require(np.array_equal(npz['names'], metadata.name.to_numpy(dtype=str)), f"Cache names are not the same as {split} names!")

        # Features df w WAV file names as row index:
        extended = pd.DataFrame(npz['extended'], index=pd.Index(npz['names'], name='name'))
        # Statistics df w WAV file names as row index:
        stats = pd.DataFrame(npz['stats'], index=extended.index, columns=['wav_duration', 'rms_amplitude', 'rejection_prop'])

        # Feature matrices (80 MFCC+28 spectral):
        feature_matrices = {
                "mfcc_summary": extended.iloc[:, :80],
                "extended_summary": extended
            }
        if include_frames:
            log_mel = npz['log_mel']
            mfcc_frames = npz['mfcc_frames']
            feature_matrices["log_mel"] = log_mel
            feature_matrices["mfcc_frames"] = mfcc_frames

    labels = None
    if split != "test":
        labels = metadata.set_index('name').label.reindex(extended.index)  # Make WAV file names the index and align with features.

        # Add hashed labels:
        config['label_hash'] = hashlib.sha256(metadata[['name', 'label']].to_csv(index=False).encode()).hexdigest()

    return feature_matrices, labels, stats, config


# -----------------------------------------------------------------------------------------------------------------


# Sample MFCC frames:
# Ensure each WAV contributes the same nr of frames for GMM train.
def sample_mfcc_frames(X,n_frames,seed):
    valid = np.isfinite(X).all(axis=2) # Check all 20 MFCC coeffs are finite.
    counts = valid.sum(axis=1,keepdims=True)

    if counts.all() and 1 <= n_frames <= X.shape[1]:
        # Random nr gen:
        random_nr_gen = np.random.default_rng(seed)

        # Random order valid frames && put rejected frames at the end:
        random_vals = random_nr_gen.random(valid.shape)
        replaced_frames = np.where(valid, random_vals, np.inf) # Replace with +inf.
        order = np.argsort(replaced_frames,axis=1)

        # Broadcast same seq across every WAV:
        positions = np.arange(n_frames) # 0, ... n_frames-1
        wav_seq_shape = (len(X),n_frames)
        ranks = np.broadcast_to(positions, wav_seq_shape)

        # SWOR if possible else repeat:
        random_postions = random_nr_gen.integers(0, counts, size=ranks.shape)
        ranks = np.where(
            ranks<counts, # is each pos within the valid section of order?
            ranks,
            random_postions
        )

        # Convert ranks to OG frame indices:
        og_indices = np.take_along_axis(order,ranks,axis=1)
        wav_obs_indices = np.arange(len(X))[:, None]
        sampled_mfcc_frames = X[og_indices,wav_obs_indices]
        return sampled_mfcc_frames

    return None
