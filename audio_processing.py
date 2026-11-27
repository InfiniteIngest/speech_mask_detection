import pandas as pd
import numpy as np
import librosa


def read_audio(path):
    # sr=None => librosa won't resample audio to its default sr.
    # mono=False => keep OG audio channels.
    y, sr = librosa.load(path, sr=None, mono=False, dtype=np.float32)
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

    # Magnitude spectogram => measure strength of freqs.
    magnitude_spectogram = np.abs(complex_stft)
    # Power spectogram => squared strength of freqs.
    power_spectogram = magnitude_spectogram ** 2

    # Frame RMS(Root Mean Square) => measure amplitude (signal strength) in short windows => detect silence+low energy.
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=window_hop, center=False)[0]

    # FFT freqs => map freq slots to physical freqs:
    #   - The power spectogram contains freq slots indexed by ints.
    #   - But the slot index doesn't correspond to the physical freq in Hertz.
    #     => So I gotta map them.
    fft_frequencies = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    return n_fft, magnitude_spectogram, power_spectogram, rms, fft_frequencies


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


def summarize(values):
    # Mean, std dev, 10th & 90th percentiles.
    return np.column_stack((
        values.mean(axis=1),
        values.std(axis=1),
        np.percentile(values, [10, 90], axis=1).T
    )).ravel()


def extract_features(y, sr=16000, apply_rms_filter=True):
    n_fft, magnitude_spectogram, power_spectogram, rms, fft_frequencies = frequency_analysis(y, sr)

    # Keep all frames (in case rms_filter=False)
    keep = np.ones(rms.size, dtype=bool)

    if apply_rms_filter:
        keep = rms_filter(rms=rms)

    # Mel spectogram (64 mel freq bands):
    mel = librosa.feature.melspectogram(S=power_spectogram, sr=sr, n_fft=n_fft, n_mels=64, fmax=sr/2)

    # Log-Mel spectogram:
    log_mel = librosa.power_to_db(mel, ref=1.0, top_db=None)

    # MFCC (20 coefs; 20 is librosa default):
    mfcc = librosa.feature.mfcc(S=log_mel, sr=sr, n_mfcc=20)
    # TODO: Try other n_mfcc.

    # Sum energy in 5 non-overlapping freq bands (last band includes Nyquist frequency = sr/2):

    # np.digitize() => identify the interval to which each freq belongs.
    # np.clip() bc I want 8000 Hz to still be in B4.
    band_index = np.clip(np.digitize(fft_frequencies, bins=BANDS) - 1, 0, len(BANDS) - 2)
    band_matrix = np.arange(len(BANDS)-1)[:, None] == band_index

    energy = band_matrix @ power_spectogram # Matrix multiplication with the power spectogram.

    # Energy ratios relative to first freq band (=> B1/B0, B2/B0, B3/B0, B4/B0)
    ratios = 10 * np.log10((energy[1:] + 1e-12) / (energy[:1] + 1e-12))

    # Additional spectral descriptors:
    additional_descriptors = np.vstack((
        ratios,
        librosa.feature.spectral_centroid(S=magnitude_spectogram, freq=fft_frequencies),
        librosa.feature.spectral_rolloff(S=magnitude_spectogram, freq=fft_frequencies),
        librosa.feature.spectral_flatness(S=power_spectogram, power=1.0)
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
