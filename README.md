# Speech Mask Detection

## Python files

- `metadata_processing.py` loads train.txt, validation.txt & test.txt, creates the paths to the WAV files and checks the submissions against sample_submission.txt.
- `audio_processing.py` reads the WAV files, filters the frames and extracts the features for V1 and V2.
- `audio_audit.py` checks the WAV files before and after mono conversion. All 12000 WAV files turned out to be mono anyway.
- `load_WAV_features.py` creates the cache for the extracted audio features.
- `experiment_facil.py` splits the observations into 3 folds, trains the classifiers and calculates the classification metrics.
- `classifiers.py` contains the model configurations and the functions used to train and evaluate them.
- `ensemble_facil.py` combines the predicted probabilities and finds the pair of classifiers and voting weights with the highest out-of-fold accuracy.
- `submission.py` helps generate the Kaggle submissions.
- `run_experiment_1.py` runs kNN, Linear SVM, RBF SVM and CatBoost + their ensembles.
- `run_experiment_2.py` runs CNN and 2-GMM + their ensembles.
- `plots.py` generates the plots I used in this project.

## V1 vs V2

| Parameter | V1 | V2 |
| --- | --- | --- |
| MFCC coefficients | 20 | 32 |
| Mel filters | 64 | 128 |
| Frequency bands | 5 | 14 |
| Statistics per feature | 4 | 8 |
| MFCC derivatives | NO | YES |
| Integrated spectral features | NO | YES |
| Linear-band representation | NO | YES |
| Conditioned spectral features | NO | YES |
| Waveform statistics | NO | YES |

### V1 frequency bands

| Id | Interval (Hz) | Frequency bins |
| --- | --- | --- |
| B0 | [0, 1000) | 0-31 |
| B1 | [1000, 2000) | 32-63 |
| B2 | [2000, 4000) | 64-127 |
| B3 | [4000, 6000) | 128-191 |
| B4 | [6000, 8000] | 192-256 |

### V2 frequency bands

| Id | Interval (Hz) | Frequency bins |
| --- | --- | --- |
| B0 | [0, 500) | 0-15 |
| B1 | [500, 1000) | 16-31 |
| B2 | [1000, 1500) | 32-47 |
| B3 | [1500, 2000) | 48-63 |
| B4 | [2000, 2500) | 64-79 |
| B5 | [2500, 3000) | 80-95 |
| B6 | [3000, 3500) | 96-111 |
| B7 | [3500, 4000) | 112-127 |
| B8 | [4000, 4500) | 128-143 |
| B9 | [4500, 5000) | 144-159 |
| B10 | [5000, 5500) | 160-175 |
| B11 | [5500, 6000) | 176-191 |
| B12 | [6000, 7000) | 192-223 |
| B13 | [7000, 8000] | 224-256 |

### V2 frame groups

| Group Id | Purpose | Type |
| --- | --- | --- |
| 1 | quietest 25% of frames | Ranked by RMS |
| 2 | middle 50% of frames | Ranked by RMS |
| 3 | loudest 25% of frames | Ranked by RMS |
| 4 | top 25% of frames | Ranked by proportion of spectral power > 4 kHz |

### Feature extraction arguments

| Param | Default | Purpose |
| --- | --- | --- |
| `--n-mfcc` | 32 | Nr. of MFCC coefficients |
| `--n-mels` | 128 | Nr. of Mel filters |
| `--mel-ref` | absolute | Mel power reference |
| `--legacy-features` | False | Enables V1 pipeline |

## Hyperparameters

I used `k = 3, 7, 15` for kNN and `C = 1, 3, 10, 30` for RBF SVM.

### CatBoost

| Id | Nr. of boosting iterations | Learning rate | Depth |
| --- | --- | --- | --- |
| 1 | 400 | 0.03 | 4 |
| 2 | 400 | 0.03 | 6 |
| 3 | 400 | 0.08 | 4 |
| 4 | 400 | 0.08 | 6 |
| 5 | 800 | 0.05 | 6 |
| 6 | 1200 | 0.03 | 6 |
| 7 | 1000 | 0.05 | 8 |
| 8 | 1500 | 0.02 | 5 |

### CNN

| Id | Pooling frequency | Learning rate |
| --- | --- | --- |
| 1 | 4 | 0.001 |
| 2 | 4 | 0.0003 |
| 3 | 8 | 0.001 |
| 4 | 8 | 0.0003 |

| Fixed hyperparameter | Value |
| --- | --- |
| Weight decay | 0.0001 |
| Dropout | 0.25 |
| Batch size | 64 |
| Max. epochs | 30 |
| Patience | 5 |
| Early stop | True |
| Seed | 2026 |

### 2-GMM

| Id | Nr. of Gaussian components per class | Frame aggregation strategy (trim) |
| --- | --- | --- |
| 1 | 8 | 0 |
| 2 | 16 | 0 |
| 3 | 32 | 0 |
| 4 | 8 | 0.1 |
| 5 | 16 | 0.1 |
| 6 | 32 | 0.1 |

| Fixed hyperparameter | Value |
| --- | --- |
| Covariance type | diag |
| Covariance regularization | 1e-5 |
| Max. EM iterations | 100 |
| Nr. of sampled MFCC frames per WAV file | 32 |
| Seed | 2026 |

## Commands I used

### Create cache

```bash
python load_WAV_features.py data --output artifacts/cache --include-frames --n-mfcc 32 --n-mels 128 --mel-ref absolute
```

### Experiment 1

V1 (Legacy)

```bash
python run_experiment_1.py data --output artifacts/experiment_1 --cache artifacts/experiment_1/cache --models knn linear_svm rbf_svm catboost --legacy-features --refit
```

V2 (Absolute)

```bash
python run_experiment_1.py data --output artifacts/experiment_1_absolute --cache artifacts/experiment_1_absolute/cache --models knn linear_svm rbf_svm catboost --n-mfcc 32 --n-mels 128 --mel-ref absolute --refit
```

### Experiment 2

V1 (Legacy)

```bash
python run_experiment_2.py data --output artifacts/experiment_2 --cache artifacts/experiment_2/cache --models cnn 2_gmm --legacy-features --cnn-seed 2026 --cnn-pool-freqs 4 8 --refit
```

V2 (Absolute)

```bash
python run_experiment_2.py data --output artifacts/experiment_2_absolute --cache artifacts/experiment_2_absolute/cache --models cnn 2_gmm --n-mfcc 32 --n-mels 128 --mel-ref absolute --cnn-seed 2026 --cnn-pool-freqs 4 8 --refit
```

### Generate plots

```bash
python plots.py
```
