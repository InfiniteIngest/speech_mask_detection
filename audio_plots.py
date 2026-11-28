import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from metadata_processing import load_metadata
from audio_processing import ( read_audio_mono,
                               frequency_analysis,
                               keep_frames,
                               BANDS,
                               extract_band_energy,
                               extract_mel_features,
                               create_feature_matrix,
                               conv_power_to_db,
                               frame_times )
# from audio_processing import *


def save_plot(figure, name, directory):
    dest_directory = Path(directory)
    dest_directory.mkdir(parents=True, exist_ok=True)
    dest = dest_directory / name
    figure.savefig(dest, dpi=150)


def color_bands(ax):
    # Give bands different colors:
    colors = plt.get_cmap('tab10').colors

    # Create pairs (low, high) for intervals + index each interval:
    # [0, 1000), [1000, 2000), [2000, 4000), [4000, 6000), [6000, 8000]
    for i, (low, high) in enumerate(zip(BANDS[:-1], BANDS[1:])):
        ax.axvspan(low, high, facecolor=colors[i], alpha=0.15)
        ax.axvline(low, color='gray', linewidth=0.8) # Mark freq boundaries.
        ax.text((low+high)/2, # Mid of each interval.
                0.96,
                f'B{i}',
                transform=ax.get_xaxis_transform(), # X = real data units (Hz), Y = relative pos in [0, 1].
                ha='center',
                va='top')

    ax.set_xlim(BANDS[0], BANDS[-1]) # Restrict freq to [0, 8000] (Hz) only.
    ax.set_xticks(BANDS)


def create_grouped_boxplot(no_mask, mask, poss):
    # 2 boxes per feature:
    for vals, offset, color, label in ((no_mask,-0.18,'tab:gray','no_mask'),(mask,0.18,'tab:red','mask')):
        boxes = plt.boxplot(vals,
                            positions=poss+offset,
                            widths=0.3,
                            patch_artist=True,
                            showfliers=False, # Hide outliers.
                            manage_ticks=False)

        for box in boxes['boxes']:
            box.set_facecolor(color)
            box.set_alpha(0.7)

        plt.plot([], [], color=color, linewidth=8, label=label)

    plt.legend()


def frequency_bands_plot(data_dir, name="train_fft_spectrum_5_bands.png"):
    train = load_metadata(data_dir, 'train')

    spectra = {0:[], 1:[]} # no mask vs. mask

    rows = train.itertuples(index=False)

    for row in rows:
        y, sr = read_audio_mono(row.path)
        n_fft, magnitude_spectrogram, power_spectrogram, rms, fft_frequencies = frequency_analysis(y, sr)

        # Mean power spectrogram across all time frames for each freq:
        mean_power_spectrogram = power_spectrogram.mean(axis=1)

        # Normalized spectrum (I don't want the volume of each WAV to influence the outcome):
        spectrum = mean_power_spectrogram / mean_power_spectrogram.sum()

        spectra[int(row.label)].append(spectrum)


    # Average spectrum for each class:
    no_mask = np.mean(spectra[0], axis=0)
    mask = np.mean(spectra[1], axis=0)

    # Convert power to dB:
    no_mask_db = conv_power_to_db(no_mask)
    mask_db = conv_power_to_db(mask)

    # Plot freq distributions:
    fig = plt.figure(figsize = (15,7))
    plt.plot(fft_frequencies, no_mask_db, label = 'no_mask', color='dimgray', linewidth=2.5, zorder=3)
    plt.plot(fft_frequencies, mask_db, label = 'mask', color='darkred', linewidth=2.5, zorder=3)
    color_bands(plt.gca())  # Color curr axes.
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Relative power (dB)')
    plt.title('Train FFT spectrum divided into 5 non-overlapping bands')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Save plot:
    artifacts_dir = Path(data_dir).parent / "artifacts"
    save_plot(fig, name, artifacts_dir)

    plt.show()


def band_energy_plot(data_dir, name="train_band_energy_spectrum.png", apply_rms_filter=True):
    train = load_metadata(data_dir, 'train')

    spectra = {0: [], 1: []}  # no mask vs. mask

    rows = train.itertuples(index=False)

    for row in rows:
        y, sr = read_audio_mono(row.path)
        n_fft, magnitude_spectrogram, power_spectrogram, rms, fft_frequencies = frequency_analysis(y, sr)
        keep = keep_frames(rms, apply_rms_filter)
        energy = extract_band_energy(power_spectrogram, fft_frequencies)

        # Mean energy (=linear band power):
        mean_energy = energy[:,keep].mean(axis=1)

        # Convert energy to dB:
        energy_db = conv_power_to_db(mean_energy)

        spectra[int(row.label)].append(energy_db)

    # Spectrum for each class:
    no_mask = np.asarray(spectra[0])
    mask = np.asarray(spectra[1])

    # Plot band energy:
    fig = plt.figure(figsize=(15, 7))
    positions = np.arange(len(BANDS)-1)
    create_grouped_boxplot(no_mask, mask, positions)
    plt.xticks(positions, [f'B{i}' for i in positions])
    plt.xlabel('Frequency band')
    plt.ylabel('Mean band power (dB)')
    plt.title('Training band power distributions by class')
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Save plot:
    artifacts_dir = Path(data_dir).parent / "artifacts"
    save_plot(fig, name, artifacts_dir)

    plt.show()


def extract_training_features(data_dir, ftype="extended_summary", apply_rms_filter=True):
    train = load_metadata(data_dir, 'train')
    features = create_feature_matrix(train, ftype=ftype, apply_rms_filter=apply_rms_filter)

    # Align labels with the feature matrix by WAV file name:
    features['label'] = train.set_index('name')['label'].reindex(features.index)
    return features


def extract_class(features, columns):
    # 1 WAV per row:
    no_mask = features.loc[features.label == 0, columns].to_numpy()
    mask = features.loc[features.label == 1, columns].to_numpy()
    return no_mask, mask


def mfcc_summary_plot(data_dir, features, name="train_mfcc_summary.png"):
    # Mean, std dev, 10th & 90th percentiles (4 values for each coef) * 20 coefs = 80.
    columns = list(range(0,80,4))
    no_mask, mask = extract_class(features, columns)
    poss = np.arange(20)

    # coef0 => overall level of log-Mel spectrum
    # coef1-coef19 => variations in log-Mel shape

    fig = plt.figure(figsize = (15,7))

    # Subplot for coef0:
    plt.subplot(1,2,1)
    create_grouped_boxplot(no_mask[:,:1], mask[:,:1], poss[:1])
    plt.xticks([0], ['coef0'])
    plt.ylabel('Mean MFCC per WAV')
    plt.title('0th MFCC by class')
    plt.grid(axis='y' ,alpha=0.3)

    # Subplot for coef1-coef19:
    plt.subplot(1,2,2)
    create_grouped_boxplot(no_mask[:,1:], mask[:,1:], poss[1:])
    plt.xticks(poss[1:])
    plt.xlabel('Coefficient index')
    plt.ylabel('Mean MFCC per WAV')
    plt.title('MFCC coef1-coef9 by class')
    plt.grid(axis='y' ,alpha=0.3)
    plt.tight_layout()

    # Save plot:
    artifacts_dir = Path(data_dir).parent / "artifacts"
    save_plot(fig, name, artifacts_dir)

    plt.show()



if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent / "data"
    apply_rms_filter = True
    ftype = "extended_summary"
    training_features = extract_training_features(data_dir=data_dir, ftype=ftype, apply_rms_filter=apply_rms_filter)

    # frequency_bands_plot(data_dir=data_dir)
    # band_energy_plot(data_dir=data_dir, apply_rms_filter=apply_rms_filter)
    # mfcc_summary_plot(data_dir=data_dir, features=training_features)