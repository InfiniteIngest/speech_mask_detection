import numpy as np
import librosa


def read_audio(path):
    # sr=None => librosa won't resample audio to its default sr.
    # mono=False => keep OG audio channels.
    y, sr = librosa.load(path, sr=None, mono=False, dtype=np.float32)
    return y, sr


def mono_and_resample_audio(y, sr, target_sr=None):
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
    n_ftt = int(2 ** np.ceil(np.log2(window)))

    # Short-Time Fourier Transform(STFT) => analyze how a signal's frequency and phase content change over time
    # by splitting the signal into short, overlapping segments and taking the Fourier transform of each segment.
    # (librosa outputs a matrix of complex numbers)
    complex_stft = librosa.stft(y, n_fft=n_ftt, win_length=window, hop_length=window_hop, center=False)
    # center=False bc I don't want librosa to pad the original audio signal at its boundaries before extracting frames.

    # Magnitude spectogram => measure strength of freqs.
    magnitude_spectogram = np.abs(complex_stft)
    # Power spectogram => squared strength of freqs.
    power_spectogram = magnitude_spectogram ** 2

    # Frame RMS(Root Mean Square) => measure amplitude (signal strength) in short windows => detect silence+low energy.
    rms = librosa.feature.rms(y=y, frame_length=n_ftt, hop_length=window_hop, center=False)[0]

    # FFT freqs => map freq slots to physical freqs:
    #   - The power spectogram contains freq slots indexed by ints.
    #   - But the slot index doesn't correspond to the physical freq in Hertz.
    #     => So I gotta map them.
    fft_frequencies = librosa.fft_frequencies(sr=sr, n_fft=n_ftt)

    return power_spectogram, rms, fft_frequencies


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