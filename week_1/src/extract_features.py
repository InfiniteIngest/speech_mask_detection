import numpy as np
import librosa


# Short-time Fourier transform
def stft_power(waveform, sample_rate):
    signal = np.asarray(waveform, dtype=np.float32)

    if signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("Audio doesn't have the correct format.")

    n_fft = max(32, round(sample_rate * 0.025))
    hop = max(1, round(sample_rate * 0.010))
    signal = np.pad(signal, (0, max(0, n_fft - signal.size)))
    power = np.abs(librosa.stft(signal,
                                n_fft=n_fft,
                                hop_length=hop,
                                center=False)) ** 2

    return power, n_fft


def power_to_logmel(power, sample_rate, n_fft, n_mels):
    mel = librosa.feature.melspectrogram(S=power, sr=sample_rate, n_fft=n_fft, n_mels=n_mels)

    logmel = librosa.power_to_db(mel + 1e-10)
    return logmel


def extract_spectogram(waveform, sample_rate, n_mels=64):
    power, n_fft = stft_power(waveform, sample_rate)

    spectogram = power_to_logmel(power, sample_rate, n_fft, n_mels)
    return spectogram


def extract_feature_vector(waveform, sample_rate, n_mels=64, n_mfccs=20):
    power, n_fft = stft_power(waveform, sample_rate)
    mfcc = librosa.feature.mfcc(S=power_to_logmel(power, sample_rate, n_fft, n_mels), n_mfccs=n_mfccs)
    frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    cutoff = min(2500, sample_rate / 2)

    low = power[frequencies <= cutoff]
    high = power[frequencies >= cutoff]
    loglow = low.mean() + 1e-10
    loghigh = high.mean() + 1e-10

    ratio = np.log10(loglow / loghigh)
    spectal_centroid = (frequencies[:, None]*power).sum() / (power.sum() + 1e-10)

    feature_vector = np.r_[mfcc.mean(axis=1), mfcc.std(axis=1), ratio, spectal_centroid]
    return feature_vector