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


def frequency_analysis(y, sr, legacy=False):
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
    if legacy:  # Reprod OG RMS:
        rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=window_hop, center=False)[0]
    else:
        rms = librosa.feature.rms(S=magnitude_spectrogram, frame_length=n_fft)[0] # Hann window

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

LEGACY_BANDS = (0, 1000, 2000, 4000, 6000, 8000) # 5 non-overlapping freq bands.

# B0: [0, 1000) => slots 0-31
# B1: [1000, 2000) => slots 32-63
# B2: [2000, 4000) => slots 64-127
# B3: [4000, 6000) => slots 128-191
# B4: [6000, 8000] => slots 192-256

BANDS = (0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 7000, 8000) # 14 non-overlapping freq bands.
LINEAR_BANDS = tuple(range(0,8001,250)) # Normalized linear-freq representation => 32 equally spaced freq bands.
N_MFCC = 32
N_MELS = 128
MEL_REF = "absolute"
N_STATS = 8


def extract_band_energy(power_spectrogram, fft_frequencies, bands=BANDS):
    # Sum energy in non-overlapping freq bands (last band includes Nyquist frequency = sr/2):

    # np.digitize() => identify the interval to which each freq belongs.
    # np.clip() bc I want 8000 Hz to still be in B4.
    band_index = np.clip(np.digitize(fft_frequencies, bins=bands) - 1, 0, len(bands) - 2)
    band_matrix = np.arange(len(bands) - 1)[:, None] == band_index

    energy = band_matrix @ power_spectrogram  # Matrix multiplication with the power spectrogram.
    return energy


def extract_band_ratios(energy):
    eps = 1e-12 # 10^(-12) to prevent div by 0

    # Energy ratios relative to first freq band (=> B1/B0, B2/B0, B3/B0, B4/B0, ...)
    ratios = 10 * np.log10((energy[1:] + eps) / (energy[:1] + eps))
    return ratios


def extract_mel_features(power_spectrogram, sr, n_fft, n_mels=N_MELS, mel_ref=MEL_REF):
    # Mel spectrogram (64 mel freq bands):
    mel = librosa.feature.melspectrogram(S=power_spectrogram, sr=sr, n_fft=n_fft, n_mels=n_mels, fmax=sr / 2)

    # log-Mel spectrogram(opt relative to max pwr in curr WAV):
    if mel_ref == "max":
        ref = np.max
    else:
        ref = 1.0

    log_mel = librosa.power_to_db(mel, ref=ref, top_db=None)
    return mel, log_mel


def summarize(values, legacy=False):
    # OG impl: Mean, std dev, 10th & 90th percentiles.
    if legacy:
        percentiles = np.percentile(values,[10,90],axis=1)
    else:
        percentiles = np.percentile(values, [10, 90, 25, 50, 75], axis=1)

    stats = (
        values.mean(axis=1),
        values.std(axis=1),
        percentiles.T
    )

    if not legacy:
        stats += (percentiles[4] - percentiles[2],)  # IQR=Q75-Q25.

    return np.column_stack(stats).ravel()


# Gain-invariant spectral descriptors:
def relative_power_db(power, axis=0):
    # Floor relative to total power(not abs recording amp anymore)
    total = power.sum(axis=axis, keepdims=True)
    relative = np.divide(power, total, out=np.zeros_like(power), where=total > 0) # zeros where div by 0.

    # Normalize power relative to total power before converting to dB:
    normalized = 10 * np.log10(np.maximum(relative, 1e-12))
    return normalized


# Integrated spectral energy ratios:
# previously: individual frame-lvl ratios.
# now: individual frame-lvl ratios + ratios of accumulated spectral energies.
def integrated_spectral_feats(power,freqs):
    # Ratio of summed energies:
    # power = (freqs, nr of time frames) = (F,T).
    spectrum = power.sum(axis=1) # (F,T) => (F,).
    energy = extract_band_energy(power,freqs).sum(axis=1) # (F,T) => (B,T) => (B,).
    relative = relative_power_db(energy) # (B,) => relative dB
    ratios = relative[1:] - relative[0]

    # Broad-band and high-frequency ratios:
    broad = extract_band_energy(power,freqs,bands=LEGACY_BANDS).sum(axis=1) # set of freq intervals == LEGACY_BANDS.

    first_two_summed = broad[:2].sum()
    others_summed_0 = broad[2:].sum()
    low_band_and_high_band_energy_0 = np.array([first_two_summed, others_summed_0])
    broad_ratios = relative_power_db(low_band_and_high_band_energy_0)[1]

    first_three_summed = broad[:3].sum()
    others_summed_1 = broad[3:].sum()
    low_band_and_high_band_energy_1 = np.array([first_three_summed, others_summed_1])
    high_ratio = relative_power_db(low_band_and_high_band_energy_1)[1]

    broad_db = relative_power_db(broad)
    high_ratios = np.array([broad_ratios, high_ratio, broad_db[3] - broad_db[2], broad_db[4] - broad_db[3]])

    # Spectral slopes(dB/kHz) (=rate at which spectral power changes as frequency increases):
    # Linear FFT bins of equal width.
    spectrum_db = relative_power_db(spectrum)
    slopes = []
    freq_intervals = [(1000,4000),(4000,8000)]

    for low,high in freq_intervals:
        keep = (freqs >= low) & (freqs <= high) # bools => which FFT bins belong to curr freq interval.
        x = freqs[keep] / 1000 # Only keep relevant freqs.
        corr_pwr = spectrum_db[keep]
        first_deg_poly = np.polyfit(x, corr_pwr, 1)
        slopes.append(first_deg_poly[0])

    features = np.concatenate((ratios, high_ratios, slopes))
    return features


# Separate frames based on acoustics:
def cond_spectral_features(power, freqs, rms, ratios, keep):
    # Rank by energy => quiet/medium/loud (keep OG order of frames everywhere else).
    order = np.argsort(rms,kind='stable') # indices sort by RMS.
    n_frames = len(order)
    quarter = max(1, n_frames // 4)

    # quiet => bottom 25% RMS
    # medium => middle 50% RMS
    # loud => top 25% RMS
    groups = [order[:quarter], order[quarter:-quarter], order[-quarter:]]

    # Exclude silence even when RMS filter off:
    active = np.flatnonzero(keep & keep_frames(rms, True)) # not silent frames
    # Prop high freq energy per frame:
    total = power.sum(axis=0)
    high = power[freqs >= 4000].sum(axis=0)
    high_prop = np.divide(high, total, out=np.zeros_like(high), where=total > 0)
    n_active_frames = len(active)
    n_high = max(1, n_active_frames // 4)

    active_high_prop = high_prop[active]
    high_prop_order = np.argsort(active_high_prop, kind="stable")
    top_high_indices = high_prop_order[-n_high:]
    high_freq_frames = active[top_high_indices]
    groups.append(high_freq_frames)

    summaries = []
    for group in groups:
        if not len(group):
            group = order # For pty groups.

        mean_frame_spectral_ratios = ratios[:, group].mean(axis=1) # (R,G) => (R,)
        selected_integrated_spectral_features = integrated_spectral_feats(power[:, group], freqs)
        summaries.extend((mean_frame_spectral_ratios, selected_integrated_spectral_features))

    summary = np.concatenate(summaries)
    return summary


# Waveform stats:
def wave_stats(y, rms, sr):
    eps = 1e-12
    rms_db = 20 * np.log10(np.maximum(rms, eps))
    peak_amp = np.max(np.abs(y))
    squared_amps = y ** 2
    mean_squared_amp = np.mean(squared_amps)
    rms_amp = np.sqrt(mean_squared_amp)
    global_rms_db = 20 * np.log10(np.maximum(rms_amp, eps))
    rms_std = np.std(rms)
    rms_median = np.median(rms)
    p_range_db = np.percentile(rms_db,90)-np.percentile(rms_db,10)
    crest_factor = peak_amp/max(rms_amp,eps)
    rejection_prop = 1 - rms_filter(rms).mean()
    mean_zcr = librosa.feature.zero_crossing_rate(y,frame_length=round(sr*0.025),hop_length=round(sr*0.01),center=False).mean() # amplitude goes to 0.

    stats = np.array([global_rms_db,rms_std,rms_median,p_range_db,crest_factor,rejection_prop,mean_zcr])
    return stats


def extract_features(y, sr=16000, apply_rms_filter=True, n_mfcc=N_MFCC, n_mels=N_MELS, mel_ref=MEL_REF, legacy=False):
    if legacy:
        n_mfcc = 20
        n_mels = 64
        mel_ref = "absolute"

    n_fft, magnitude_spectrogram, power_spectrogram, rms, fft_frequencies = frequency_analysis(y, sr, legacy=legacy)
    keep = keep_frames(rms=rms, apply_rms_filter=apply_rms_filter)

    # Extract Mel spectrogram && log-Mel spectrogram:
    mel, log_mel = extract_mel_features(power_spectrogram, sr, n_fft, n_mels, mel_ref)
    # Extract MFCC features:
    mfcc = librosa.feature.mfcc(S=log_mel, sr=sr, n_mfcc=n_mfcc)
    # Extract band energy:
    if legacy:
        bands = LEGACY_BANDS
    else:
        bands = BANDS
    energy = extract_band_energy(power_spectrogram, fft_frequencies,bands=bands)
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
    mfcc_summary = summarize(mfcc[:, keep], legacy=legacy)

    if not legacy:
        # Compute deltas before apply RMS filter:
        n_frames = mfcc.shape[1]
        if n_frames % 2 != 0: # librosa reqs odd window width >= 3 && < 9.
            odd_width = n_frames
        else:
            odd_width = n_frames - 1

        window_width = min(9, odd_width)
        if window_width >= 3:
            delta = librosa.feature.delta(mfcc, width=window_width)
            delta2 = librosa.feature.delta(mfcc, width=window_width, order=2)
        else:
            delta = delta2 = np.zeros_like(mfcc)

        mfcc_summary = np.concatenate((
            mfcc_summary,
            summarize(delta[:, keep]),
            summarize(delta2[:, keep])
        ))

        additional_descriptors = np.vstack((
            additional_descriptors,
            librosa.feature.spectral_bandwidth(S=magnitude_spectrogram, freq=fft_frequencies),
            librosa.feature.spectral_rolloff(S=magnitude_spectrogram, freq=fft_frequencies, roll_percent=0.95)
        ))

    # Extended summary:
    additional_descriptors_summary = summarize(additional_descriptors[:, keep],legacy=legacy)
    extended_summary = np.concatenate((mfcc_summary, additional_descriptors_summary))

    if not legacy:
        linear_energy = extract_band_energy(power_spectrogram, fft_frequencies, LINEAR_BANDS)
        linear_db = relative_power_db(linear_energy)
        integrated = integrated_spectral_feats(power_spectrogram[:, keep], fft_frequencies)
        conditioned = cond_spectral_features(power_spectrogram, fft_frequencies, rms, ratios, keep)

        extended_summary = np.concatenate((
            extended_summary, integrated, summarize(linear_db[:, keep]),
            conditioned, wave_stats(y, rms, sr)
        ))

    extracted_features = {
        "mfcc_summary": mfcc_summary,
        "extended_summary": extended_summary,
        "log_mel": log_mel,
        "mfcc_frames": mfcc[:, keep],
        "rms_filter": keep,
        "rms": rms
    }

    return extracted_features


def extract_features_from_file(path, apply_rms_filter=True, **feature_kwargs):
    y, sr = read_audio(path)
    y, sr = mono_and_optionally_resample_audio(y, sr)
    extracted_features = extract_features(y, sr, apply_rms_filter=apply_rms_filter, **feature_kwargs)
    return extracted_features


def create_feature_matrix(metadata, ftype="extended_summary", apply_rms_filter=True, **feature_kwargs):
    matrix = np.stack([extract_features_from_file(path, apply_rms_filter=apply_rms_filter, **feature_kwargs)[ftype] for path in metadata.path])
    df = pd.DataFrame(matrix, index=metadata.name)
    return df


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
FEATURE_V = "Spectral-V2"
PREPROCESSING_V = "STFT-RMS40" # relative -40 dB RMS threshold for windowed frames.


def feature_config(n_mfcc=N_MFCC, n_mels=N_MELS, mel_ref=MEL_REF, legacy=False):
    if legacy:
        return {
            "feature_version":"MFCC20-Mel64-V1",
            "preprocess_version":"RMS40",
            "n_mfcc":20,
            "n_mels":64,
            "mel_ref":"absolute",
            "legacy":True
        }

    return {
        "feature_version":f"{FEATURE_V}-MFCC{n_mfcc}-Mel{n_mels}-{mel_ref}",
        "preprocess_version":PREPROCESSING_V,
        "n_mfcc":n_mfcc,
        "n_mels":n_mels,
        "mel_ref":mel_ref,
        "legacy":False
    }


# Recover feat extract from saved experiments:
def feature_settings(config):
    # Det if legacy code or not:
    feature_version = config.get("feature_version")
    legacy = config.get("legacy", feature_version == "MFCC20-Mel64-V1")

    # Default params:
    if legacy:
        default_n_mfcc = 20
        default_n_mels = 64
    else:
        default_n_mfcc = N_MFCC
        default_n_mels = N_MELS

    # Recover params:
    n_mfcc = config.get("n_mfcc", default_n_mfcc)
    n_mels = config.get("n_mels", default_n_mels)
    mel_ref = config.get("mel_ref", MEL_REF)
    settings = {
        "n_mfcc": n_mfcc,
        "n_mels": n_mels,
        "mel_ref": mel_ref,
        "legacy": legacy
    }

    # Gen config based on recovered settings:
    expected_config = feature_config(**settings)
    # Valid feature extraction && preprocess compatibility:
    for key in ("feature_version", "preprocess_version"):
        saved_version = config.get(key)
        expected_version = expected_config[key]
        require(saved_version == expected_version,f"Incompatibility between {key} & {saved_version}!")

    return settings


# CL args funcs:
def add_feat_args(parser):
    parser.add_argument("--n-mfcc", type=int, default=N_MFCC)
    parser.add_argument("--n-mels", type=int, default=N_MELS)
    parser.add_argument("--mel-ref", choices=["absolute","max"], default=MEL_REF)
    parser.add_argument("--legacy-features", action="store_true")


def feat_args(args):
    return {
        "n_mfcc":args.n_mfcc,
        "n_mels":args.n_mels,
        "mel_ref":args.mel_ref,
        "legacy":args.legacy_features
    }



def load_features(data_dir, output, apply_rms_filter=True, split="train", include_frames=False, **feature_kwargs):
    metadata = load_metadata(data_dir, split)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    config = feature_config(**feature_kwargs) | {"apply_rms_filter":apply_rms_filter}
    settings = feature_settings(config)
    cache = output / f"{split}_{config['feature_version']}_{config['preprocess_version']}_{apply_rms_filter}_{include_frames}.npz"

    if not include_frames and not cache.exists():
        full_cache = output / (f"{split}_{config['feature_version']}_"f"{config['preprocess_version']}_"f"{apply_rms_filter}_True.npz")
        if full_cache.exists():
            cache = full_cache

    if not cache.exists():
        rows = []
        stats = []
        mel_rows = []
        mfcc_rows = []
        metadata_rows = metadata.itertuples(index=False)

        for row in metadata_rows:
            y, sr = read_audio(row.path)
            features = extract_features(y, sr, apply_rms_filter=apply_rms_filter, **settings)
            rows.append(features['extended_summary'])

            wav_duration = y.size / sr
            ms_amplitude = np.mean(y**2) # mean squared
            rms_amplitude = np.sqrt(ms_amplitude) # root mean squared
            rejection_prop = 1-features["rms_filter"].mean()
            stats.append([wav_duration, rms_amplitude, rejection_prop])

            if include_frames:
                mel_rows.append(features['log_mel'].astype(np.float32))
                frames = np.full((features["rms"].size,settings["n_mfcc"]), np.nan, dtype=np.float32)
                frames[features["rms_filter"]] = features["mfcc_frames"].T
                mfcc_rows.append(frames)

        arrs = {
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

        # MFCC summary:
        n_mfcc = settings["n_mfcc"]
        if settings["legacy"]:
            n_stats = 4
        else:
            n_stats = N_STATS * 3
        mfcc_size = n_mfcc * n_stats

        feature_matrices = {
            "mfcc_summary": extended.iloc[:, :mfcc_size],
            "extended_summary": extended
        }

        if include_frames:
            feature_matrices["log_mel"] = npz['log_mel']
            feature_matrices["mfcc_frames"] = npz['mfcc_frames']

    labels = None
    if split != "test":
        labels = metadata.set_index('name').label.reindex(extended.index) # Make WAV file names the index and align with features.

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
        sampled_mfcc_frames = X[wav_obs_indices,og_indices]
        return sampled_mfcc_frames
