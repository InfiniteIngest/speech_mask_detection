import numpy as np
import matplotlib.pyplot as plt
import librosa
from pathlib import Path

from metadata_processing import load_metadata
from audio_processing import frequency_analysis


def frequency_plot(data_dir):
    train = load_metadata(data_dir, 'train')

    spectra = {0:[], 1:[]} # no mask vs. mask

    rows = train.itertuples(index=False)

    for row in rows:
        y, sr = librosa.load(row.path, sr=None, mono=True) # mono=True => audio channels will be averaged into one.

        n_fft, magnitude_spectogram, power_spectogram, rms, fft_frequencies = frequency_analysis(y, sr)

        # Mean power spectogram across all time frames for each freq:
        mean_power_spectogram = power_spectogram.mean(axis=1)

        # Normalized spectrum (I don't want the volume of each WAV to influence the outcome):
        spectrum = mean_power_spectogram / mean_power_spectogram.sum()

        spectra[int(row.label)].append(spectrum)


    # Average spectrum for each class:
    no_mask = np.mean(spectra[0], axis=0)
    mask = np.mean(spectra[1], axis=0)

    # Convert power to dB:
    no_mask_db = 10 * np.log10(no_mask)
    mask_db = 10 * np.log10(mask)

    # Plot freq distributions:
    plt.figure(figsize = (15,7))
    plt.plot(fft_frequencies, no_mask_db, label = 'no_mask')
    plt.plot(fft_frequencies, mask_db, label = 'mask')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power (dB)')
    plt.title('Train spectrum by class')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Save plot:
    artifacts_dir = Path(data_dir).parent / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(artifacts_dir / "train_spectrum.png", dpi=150)

    plt.show()



if __name__ == "__main__":
    frequency_plot("data")