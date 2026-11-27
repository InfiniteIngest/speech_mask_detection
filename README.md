# SPEECH MASK DETECTION — COMPETITION GAMEPLAN

## 0. Non-negotiable facts and deadlines

| Item | Verified from project files |
|---|---|
| Task | Binary speech-mask classification from WAV utterances |
| Label 0 | No surgical mask |
| Label 1 | Surgical mask |
| Train / validation / test | 8,000 / 1,000 / 3,000 utterances |
| Main metric | Accuracy on hidden test |
| Public / private | Approximately 30% / 70% of test; about 900 / 2,100 examples |
| Competition end | 21 Dec 2026, 23:59 EET (the posted time uses a malformed AM/PM notation) |
| Project report deadline | 23 Dec 2026, 23:59 EET (same notation caveat) |
| Submissions | At most 3 per day; final submission-count rules are inconsistent in the handout |
| Report | At least three pages of prose, excluding tables and figures |
| Submission bundle | `P1_{family_name}_{first_name}_{group}.zip` containing a same-named folder with flat `.py` files and a same-named PDF; no data |

**Direct audit of `sample_submission.txt`:** header `name,label`; exactly 3,000 unique names; every sample label is `1`; IDs run continuously from `300001.wav` through `303000.wav` in shuffled order. This only reveals the prediction template, NOT hidden truth or the actual official baseline accuracy. Never use a numeric filename as a model input.

**Rules / risks**

- No extra data or pretrained models. Using standard library implementations to fit a model from scratch on the provided training data is conceptually different from importing pretrained weights, but verify any unusual library or AI assistance with the instructor.
- Do not copy-paste web code, including sample code from YouTube or repositories. Study concepts, write your own implementation, credit conceptual sources in the report. Check the course policy for any restrictions on AI-assisted coding.
- One person per team, one account, full name on leaderboard.
- No sharing code or data outside teams. Before uploading unreleased WAVs or labels to any third-party service, including an AI chat, ask the professor if that is permitted. Use local analysis if unsure.
- The rules say to choose **two** private-final submissions in the evaluation section but allow **up to three** in the competition-rules section. Ask the professor/Kaggle competition UI which governs; plan two finalists so you are safe under the stricter instruction.
- Make deadline buffers: aim for final competition submission by 20 Dec, and complete the ZIP on 22 Dec.

## 0.1 Real dataset — verified on 27 Nov 2026

Extract `unibuc-speech-mask.zip` into a directory named `data/` (or pass the actual directory to the scripts). Its layout is:

```text
data/
    train.txt                  # headerless: name,label
    validation.txt             # headerless: name,label
    test.txt                   # headerless: name
    sample_submission.txt      # header: name,label
    train/train/*.wav
    validation/validation/*.wav
    test/test/*.wav
    archive/sample_submission.txt  # identical copy; not used
```

The full native-rate audit decoded all 12,000 WAVs successfully using librosa. No missing/extra WAV names, exact decoded PCM duplicates, fully silent clips or samples at the full-scale clipping threshold were found. Test metadata and submission template have identical order. No speaker/session metadata was supplied. Near-duplicate or speaker overlap has not been ruled out.

| Split | Files | Label 0 | Label 1 | Mean RMS | Mean low-energy frame fraction |
|---|---:|---:|---:|---:|---:|
| Train | 8,000 | 3,924 | 4,076 | 0.1434 | 6.36% |
| Validation | 1,000 | 472 | 528 | 0.1416 | 6.33% |
| Test | 3,000 | Unknown | Unknown | 0.1380 | 6.89% |

Every file is mono, 16,000 Hz and 16,000 samples (1 second). Native Nyquist is 8 kHz. The observed training majority class is label 1 (50.95% of training labels); this is not a test accuracy. The audit's training-only class-averaged normalized spectra show lower relative power for mask speech particularly around 4–6 kHz, consistent with the physical hypothesis, not proof of predictive ability. Do not select features based on official validation/test outcomes.

## 1. Physical hypothesis: what actually reveals a mask?

A surgical mask can attenuate higher-frequency speech energy and change the spectral envelope, but the impact depends on mask, speaker, phoneme, microphone, and room. This is *not* speech-to-text and should not be treated like it. We want acoustic evidence of altered transmission, not semantic content.

Research grounding (for theory, NOT external training data):

- Nguyen et al. on acoustic voice changes: https://pmc.ncbi.nlm.nih.gov/articles/PMC7970997/
- Corey et al. on different masks and microphone geometry: https://pmc.ncbi.nlm.nih.gov/articles/PMC7857499/
- INTERSPEECH 2020 Mask Sub-Challenge overview (another dataset; its scores are not ours): https://pmc.ncbi.nlm.nih.gov/articles/PMC8489285/
- Surgical mask CNN study on mel spectrograms: https://www.isca-archive.org/interspeech_2020/illium20_interspeech.html

**Core features, in order:**

1. **Frame-level spectrum:** log-Mel filterbanks (`n_mels=64`, possibly 80) and MFCCs (`n_mfcc=20` initially), with deltas only if useful.
2. **Utterance-level aggregates:** mean, standard deviation, and selected percentiles across voiced frames; avoid flattening every time step.
3. **Mask-sensitive engineered features:** high/low-band log energy ratios, spectral centroid, roll-off, flatness, spectral slope or tilt, optional high-band energy variability. Band edges must respect the WAV Nyquist limit.
4. **Temporal information:** short speech-bearing log-Mel patches for the CNN, with utterance-level pooling/averaging of patch scores.

**First ablations:** MFCC summary only vs MFCC + high/low spectral ratios; generic feature scaling vs no scaling; speech-only vs entire recording; original-amplitude vs per-clip RMS normalization. Avoid removing exactly the high-frequency information we care about.

### Preprocessing (initial recipe now informed by the raw WAV audit)

- Full audit completed; rerun `audit.py` after extracting the archive. Keep the official split and all examples.
- Keep the verified native 16 kHz rate; no resampling, since all files already share that rate. Upsampling cannot restore frequencies above 8 kHz.
- All WAVs are mono; no stereo conversion is necessary.
- STFT: 400-sample Hann window (25 ms), 160-sample hop (10 ms), 512-point FFT, no centered edge padding; 97 frames per one-second clip.
- Use a conservative relative frame-RMS threshold of -40 dB from the clip peak frame RMS, with an absolute floor of 1e-8. Retain a full-clip comparison (`speech_only=False`); this is not a voiced-speech detector. Never discard a whole clip just because the gate is empty.
- CNN: start with complete one-second log-Mel representations (64 x 97); defer patch decisions to Week 3.
- For tabular models, fit feature scaling **inside each train fold**. CNN normalization statistics are computed from training data only. Compare global spectral normalization with per-utterance normalization; the latter may erase the desired acoustic contrast.
- First train on real provided data only. If and only if CNN overfits, try mild training-only time shifts, gain changes, and modest crop variation. Avoid aggressive high-frequency masking, low-pass filters, and synthetic masked signals without clear evidence: they can erase or fake the discriminative cue.

## 2. Five targeted model families — not a zoo

Each video is free and linked to a publicly discoverable YouTube watch page. **Tutorials are for concepts, not a license to copy code.** None of the following videos grants permission to use its *dataset* in this competition.

| Order | Model / features | Why it belongs | Compact initial grid | Stop/go signal | Free YouTube tutorial |
|---|---|---|---|---|---|
| 0 | **k-NN** on scaled MFCC + acoustic summary | Sanity check for feature geometry; inexpensive benchmark | `k={3,7,15}`, Euclidean; optionally cosine on normalized vectors | Drop if clearly below SVM on train-only CV | [Ryan & Matt — KNN Python/scikit-learn](https://www.youtube.com/watch?v=Nz73vXn5afE) |
| 1 | **RBF-SVM**, plus linear control, on scaled summaries | Strong inductive bias at 8k samples; likely high signal/effort ratio | `C={0.1,1,10}`, `gamma={scale,0.01}` after standardization | Promote if fold-stable and better than linear/k-NN | [codebasics — SVM Python, gamma and C](https://www.youtube.com/watch?v=FB5EdxAGxQg) |
| 1 | **CatBoost** on same acoustic summary | Captures interactions among spectral-band and MFCC features; useful heterogeneous ensemble member | `depth={4,6}`, `learning_rate={0.03,0.08}`, early stop on inner fold | Keep only if competitive or makes different errors | [Onur Baltaci — CatBoost classifier Python](https://www.youtube.com/watch?v=IPu9AAFys54) |
| 1 | **Small 2D CNN** on log-Mel patches, from random initialization | Learns local time-frequency speech patterns rather than global summary only | One 3-block architecture, `lr={1e-3,3e-4}`, `weight_decay=1e-4`, early stopping | Promote if repeatable accuracy and robustness justify compute | [Valerio Velardo — CNN for sound classification](https://www.youtube.com/watch?v=SQ1iIKs190Q) |
| 2 | **Class-conditional GMM likelihood ratio** on MFCC frames | Niche, generative alternative; can capture class-specific frame distributions and complement discriminative methods | One diagonal-covariance GMM per class; `components={8,16,32}` | Continue only if above majority baseline or adds ensemble diversity | [Ryan & Matt — GMM with scikit-learn](https://www.youtube.com/watch?v=oHYhMG0wZOw) |

**GMM adaptation beyond the tutorial:** Fit GMM_0 on frames from training utterances with label 0 and GMM_1 on frames from label 1. For each unseen utterance, compute the mean per-frame log-likelihood under each GMM; add train-derived log class priors; choose the larger score. Balance the *number of sampled frames per utterance*, or long utterances dominate estimation. The linked video teaches how to fit a GMM; the supervised two-GMM likelihood-ratio classifier is your implementation task.

**CNN specification:** Log-Mel input; 3 convolutional blocks with roughly 32/64/128 channels; normalization + ReLU + local pooling; adaptive temporal pooling; modest dropout (~0.2–0.3); binary logit output. Start from random weights, use AdamW + BCEWithLogitsLoss or two-logit cross-entropy consistently. Predict at utterance level, averaging probabilities from deterministic crops if needed. Use internal train-fold early stopping; never tune early stopping by peeking at test results.

**Non-model resource videos:**

- [Extract Mel spectrograms with PyTorch/Torchaudio — Valerio Velardo](https://www.youtube.com/watch?v=lhF_RVa7DLE)
- [Compute MFCC with Librosa — EKB PhD](https://www.youtube.com/watch?v=U5xC__HZxM8)
- [PyTorch for audio, entire series — The Sound of AI](https://www.youtube.com/playlist?list=PL-wATfeyAMNoirN4idjev6aRu8ISZYVWm)

**Not in the first wave:** pretrained Wav2Vec2/HuBERT/PANN/Whisper (prohibited), giant transformers from scratch (poor data/compute ratio), raw-waveform mega-CNNs (unnecessary complexity), exhaustive architecture search, indiscriminate mel frequency masking. Read about Fisher vectors only if the five above reveal a reason; they have appeared in related speech-mask work, but they are not in the committed trial budget.

## 3. Experiment design and decision rules

### Splitting and leakage

1. The official **1,000-sample validation set remains untouched during the initial search**; reserve it for a limited, recorded shortlist check and required report metrics.
2. Perform **3-fold stratified CV within the 8,000 training examples** for model screening. If true speaker/session IDs exist and overlap, instead use a **speaker/session group-aware strategy** that keeps correlated utterances together; preserve class representation as possible. If group metadata are missing, note that random CV may overestimate unseen-speaker performance.
3. Fit scaler, PCA (if used), imputers, GMMs, early-stopping validation, and any learned transforms **inside each fold only**. Never fit these using full train + validation before comparing candidates.
4. Check near duplicates and train/validation recording artifacts. Report both official validation performance and any stricter group-aware diagnostic; do not silently alter official validation membership.
5. Keep a strong majority-class baseline from actual training labels. The provided all-ones submission is a *template*, not proof of a baseline score.

### Metrics and uncertainty

- **Competition objective:** utterance-level accuracy. Also log precision/recall/F1 for class 1, macro F1, confusion matrix, and class support (report requirement). Record per-class recall if class imbalance appears.
- 1,000 validation examples means one changed answer moves accuracy by **0.1 percentage points**. Differences of a few examples are not compelling by themselves.
- Approximate public size: 900. At 80% true accuracy, the standard error for public accuracy is ~1.33 percentage points; its exact value varies with true accuracy and sample allocation. The public rank is noisy.
- Prefer consistent improvements across folds and comparable validation results. When two models are close, use the *paired* pattern of disagreements and/or a paired bootstrap over utterances, not two independent point scores.
- Keep probability outputs or decision values for evaluating complementarity. Calibrate SVM scores on train folds if blending with CNN/CatBoost; do not treat uncalibrated decision margins as probabilities.

### Finite experimental budget

| Phase | Maximum substantial configurations | Purpose |
|---|---:|---|
| Controls | 4 | Majority + 3 k-NN settings |
| SVM | 7 | 1 linear + up to 6 RBF settings |
| CatBoost | 4 | Depth and learning-rate coarse comparisons |
| CNN | 3 runs | Initial model; one focused fix; one independent seed |
| GMM | 3 | 8/16/32 components |
| Ensemble | 3 | Top 2 model averaging, + optional third, threshold check |

This is a **ceiling**, not a to-do quota. Stop weak lines early and reuse cached features. Record every attempt, including failures, so the report is easy.

### Acceptance / escalation policy

- **First signal:** must beat the observed training-majority baseline on honest internal CV.
- **Promotion:** improvement reproducible across folds or close enough to the leader with demonstrably different error patterns.
- **Optional second pass:** only for a model family that is competitive; target a diagnosed failure mode (feature damage, overfitting, speaker confound, silent speech) rather than random changes.
- **Ensemble:** test only 2–3 CV-prediction-based combinations of the top complementary models. Choose combination weights and any class threshold on training out-of-fold predictions; verify on the 1,000 provided validation examples; avoid optimizing over test leaderboard feedback.
- **Final training:** after all selection decisions, optionally refit the chosen pipeline on train + validation using fixed hyperparameters. Preserve an earlier untouched validation evaluation and clearly distinguish it from the final refitted model. Be aware that post-refit performance is not itself measurable without further untouched labels.

## 4. Week-by-week calendar and checklists

### WEEK 1 — 23–29 Nov · Infrastructure before model search

**Goal:** reproducible infrastructure and full audit of the released real WAVs before any model search.

- [ ] Read all rules; clarify the conflicting 'two vs three final submissions' wording and whether third-party data/AI uploads are permitted.
- [ ] Confirm Kaggle account displays full legal name; calendar the end and report deadline.
- [ ] Existing venv and dependencies are installed (user-confirmed); record local versions with `python -m pip freeze` if not already pinned. Week 1 uses NumPy, pandas, librosa, scikit-learn, matplotlib and joblib.
- [x] Implement and smoke-test `.py` modules for metadata, librosa audio reading, feature extraction, metrics, reproducible splits, generic train-fold fitting, inference and CSV export. No model search or real training yet.
- [x] Make a strict `validate_submission()` function: columns exactly `name,label`; 3,000 rows; same unique names as template; labels in `{0,1}`; no missing values; preserve template order.
- [x] Build unit tests with tiny synthetic arrays **for software correctness only**, never as training data; check input dimensions, NaN/inf handling, malformed audio, fixed seeds, and deterministic order.
- [x] Implement `log_run()` for the experiment ledger, machine-readable confusion matrix, predictions, config, elapsed time and metrics; tested on toy labels only. Call it for each evaluated real run starting in Week 2.
- [x] Prepare the report outline and model-experiment table (see Section 5).
- [ ] Review the MFCC and Mel tutorial, and read the linked acoustic papers for feature hypotheses.

**Data gate — completed:** all real WAVs audited. Initial feature recipe `mfcc20-mel64-band-v1`: 64 log-Mel bands, 20 MFCCs; mean/std/10th/90th percentile for each MFCC (80 features), plus the same summaries for four frequency-band power ratios (1–2, 2–4, 4–6, 6–8 kHz relative to 0–1 kHz), centroid, 85% roll-off and flatness (28 additional features, 108 total). Retain unnormalized amplitudes and full log-Mel frames. No learned transforms in feature extraction. Spectral slope is optional and deferred. Train-only fitted scaling belongs inside each fold.

**Run from the flat Python source folder** (replace `data` with the extracted data path if different):

```bash
python audit.py data
python test_week1.py data
```

- `data.py`: metadata, name/label checking, exact template-order submission export.
- `audio.py`: librosa WAV decoding, optional mono/resampling helper, shared STFT and frame energy gate.
- `audit.py`: full real-data audit, writes `artifacts/audit/` (per-clip statistics, split summary, decode errors, exact duplicates, training frequency plot).
- `features.py`: fixed-length acoustic features and frame-level representations; preserves filenames as row indices only. Import in Week 2; cache the selected recipe then.
- `experiment.py`: stratified/group-aware 3-fold split, clone-and-fit with optional fold-local scaling, prediction, metrics and experiment registry. Pass fixed seeds to stochastic estimators explicitly. Call `log_run()` after an evaluated run; fitting alone does not log metrics.
- `test_week1.py`: software-only tests, including extraction from 20 real training WAVs, mocked model fitting/inference, deterministic splits, strict submission validation and a separate toy metric/ledger test. Writes `artifacts/smoke/FAKE_DO_NOT_SUBMIT.csv` and a fixture-only registry, never a competition prediction.

All tests passed in the supplied execution environment (librosa 0.11.0); rerun locally before marking your own environment verified. Keep generated artifacts and data out of the final competition ZIP.

**Definition of done — software gate passed:** fake inference produced exactly 3,000 valid binary labels in template order; no meaningful predictions or trained classifier. Real-data audit and initial features verified. Instructor permissions, Kaggle account, dependency pinning and reading tasks remain for the participant.

### WEEK 2 — 30 Nov–6 Dec · Strong classical baselines

**Goal:** obtain a defensible internal-CV leaderboard with minimal compute.

- [ ] Use the verified metadata loader (train/validation/test files are headerless); keep official validation out of model selection.
- [ ] Audit group identity if available, file anomalies, target balance and feature distributions.
- [ ] Implement conservative speech/silence handling and extract MFCC summary + spectral-band ratios; cache feature arrays with hash/version of preprocessing recipe.
- [ ] Evaluate training-class majority and k-NN (`k=3,7,15`).
- [ ] Evaluate linear and RBF SVM with fold-fitted standardization; start with `C=0.1,1,10`, `gamma=scale,0.01`.
- [ ] Perform one targeted ablation: MFCC summary versus MFCC + frequency-band/tilt descriptors.
- [ ] Fit CatBoost in 2–4 runs on the best available features; check whether errors differ from SVM.
- [ ] Inspect errors by duration, signal energy, speaker/session if known, and class.
- [ ] Write the report's preprocessing/baseline/model-selection paragraphs and log unsuccessful settings.

**Gate:** Choose one feature recipe and 1–2 classical finalists. If no model beats majority in honest CV, revisit data labels, preprocessing, split leakage, and signal bandwidth before running deep models.

**Definition of done:** Reproducible CV table and candidate checkpoints; no reliance on public leaderboard.

### WEEK 3 — 7–13 Dec · CNN + targeted niche challenger

**Goal:** learn whether local time-frequency representation adds genuine signal.

- [ ] Implement log-Mel patch dataset with deterministic train/evaluation transforms and consistent utterance-level targets.
- [ ] Train one small CNN from random initialization; record train vs internal-fold validation loss, early-stop epoch, and confusion matrix.
- [ ] If clearly overfitting, try exactly one hypothesis-led change (more dropout, shorter crop, smaller network or modest safe augmentation).
- [ ] Retrain the best CNN once with another seed to check whether a gain is reproducible.
- [ ] Fit class-conditional MFCC-frame GMMs (`K=8,16,32`, diagonal covariance) with balanced per-utterance frame subsampling.
- [ ] Compare SVM, CatBoost, CNN, and GMM predictions on identical held-out utterances; compute pairwise disagreement and oracle complementarity (analysis only, not a deployable oracle).
- [ ] Evaluate the two strongest families on the official 1,000-label validation set after train-only tuning decisions are recorded. Report accuracy/precision/recall/F1, not just one number.
- [ ] Draft the model architecture, training details, and hyperparameter-results sections in the report.

**Gate:** Freeze a shortlist of two primary models plus at most one ensemble candidate. Drop GMM if it is much worse and contributes no complementary errors.

**Definition of done:** Validated top models, a reproducible comparison table, and a clear account of which hypothesis won.

### WEEK 4 — 14–20 Dec · Finalize intelligently

**Goal:** no new model family; convert evidence into reliable private-test submissions.

- [ ] Perform controlled ablations on only the leading methods (e.g., MFCC+spectral-ratio vs MFCC-only, or CNN with vs without mild training augmentations).
- [ ] Fit/calibrate probability outputs using out-of-fold training predictions as needed. Try only a few preselected ensemble combinations.
- [ ] Compare official validation results, internal-CV stability, class-specific metrics, and failure modes. Avoid leaderboard-score-only selection.
- [ ] Choose **two** finalists: e.g. best stable standalone pipeline and a complementary ensemble, or two independently strong approaches if blending is inferior.
- [ ] Consider final refit on 9,000 labeled utterances only after all decisions are frozen; document that official validation scores refer to the pre-refit models.
- [ ] Generate valid CSVs in sample-template order; verify unique names, label types and row counts.
- [ ] Make only purposeful Kaggle submissions; log timestamp, file hash, run ID, feature/model recipe and score.
- [ ] Complete report draft including all tried models, failure cases, figures/tables and citations.
- [ ] Test a clean execution path that regenerates one submission from original WAVs, without absolute paths to your workstation.
- [ ] Stage the compliant flat-code deliverable folder and check it contains no data, cache, hidden model weights from outside sources, or notebook files.

**Gate:** Freeze candidate choice no later than 20 Dec. Public leaderboard variation should not trump repeatable offline evidence.

**Definition of done:** Two validated candidate CSVs; complete and reproducible code; report substantially done.

### 21 Dec — Kaggle competition closes

- [ ] Confirm final submissions are selected in the competition UI. The statement requiring two and another allowing three conflict; follow the instructor's clarified rule, defaulting to two.
- [ ] Record submission IDs and scores. Stop experimental changes.

### 22–23 Dec — Documentation & packaging

- [ ] Check report has >=3 pages of prose excluding figures/tables; includes aim, feature choice, dataset audit, five-model screening (as tried), hyperparameters, augmentation/regularization, validation accuracy/precision/recall/F1, training/comparison tables, error analysis, limitations, and final method.
- [ ] Make the required report PDF filename: `P1_{family_name}_{first_name}_{group}.pdf`.
- [ ] Convert any remaining `.ipynb` experiments to clean, documented `.py` files; prefer original scripts from the beginning.
- [ ] Put all `.py` files and the PDF in ONE same-named folder, with **no source-code subfolders**. No dataset files.
- [ ] ZIP that folder; inspect ZIP contents programmatically. Smoke-test on a clean environment where possible.
- [ ] Send final ZIP/report to `practical.ml.fmi@gmail.com` by 23 Dec 23:59 EET according to instructor instructions, and prepare a short oral defense.


## 5. Experiment registry — append exactly one row per run

Implemented CSV header (keep registry outside submission ZIP; separate fixture runs from real runs):

```text
run_id,date,model,split_strategy,feature_version,preprocess_version,seed,config,elapsed_seconds,accuracy,precision_1,recall_1,f1_1,macro_f1,recall_0,support_0,support_1,artifact_hash,decision,notes
```

Each evaluated run has its own directory with `config.json`, `metrics.json`, `predictions.csv`, `confusion_matrix.csv`, and optionally `model.joblib`. For CV, store fold scores and hyperparameters in `config` and use aligned out-of-fold predictions for pooled metrics; compute fold mean/std separately for the report. Record failed trials separately if they produce no predictions.

Report outline (no results invented):
1. Task, competition constraints and acoustic hypothesis.
2. Dataset audit, feature recipe and leakage prevention.
3. Model families, training and hyperparameter search (at least two tested models).
4. Internal CV and official validation comparisons, precision/recall/F1 and confusion matrices.
5. Ablations, unsuccessful runs, error analysis, limitations and final approach.
6. References and reproducibility details.

Minimum example report table, fill with actual values later:

| Model | Feature family | CV acc mean±std | Official val acc | Precision (1) | Recall (1) | F1 (1) | Decision |
|---|---|---|---|---|---|---|---|
| Majority | — | TBD | TBD | TBD | TBD | TBD | Control |
| k-NN | MFCC summary | TBD | TBD | TBD | TBD | TBD | TBD |
| RBF-SVM | MFCC + spectral ratios | TBD | TBD | TBD | TBD | TBD | TBD |
| CatBoost | MFCC + spectral ratios | TBD | TBD | TBD | TBD | TBD | TBD |
| CNN | log-Mel | TBD | TBD | TBD | TBD | TBD | TBD |
| 2-GMM | frame MFCC | TBD | TBD | TBD | TBD | TBD | TBD |
| Optional ensemble | calibrated outputs | TBD | TBD | TBD | TBD | TBD | TBD |
