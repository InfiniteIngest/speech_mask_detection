# SPEECH MASK DETECTION — COMPETITION GAMEPLAN

UniBuc FMI · Practical Machine Learning · 23 Nov–21 Dec 2026

**Working principle:** fewer experiments, stronger hypotheses, reproducible evidence.  
**Display rule:** plain Markdown only; no colors, charts-as-decoration, or unnecessary tooling.  
**Status:** pre-data plan. No model has been trained; all architecture choices are hypotheses to test.

---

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

### Proposed preprocessing (conditional on the raw WAV audit)

- Inspect sample rate, channels, clip durations, RMS, silence fraction, clipping, files that fail to decode, exact duplicates, and class balance.
- If all data are at a consistent rate, keep it. If not, resample to one chosen rate. Target `16 kHz` **only if** it preserves enough useful bandwidth; a higher native rate may be justified for >8 kHz studies. Upsampling cannot restore missing information.
- Convert stereo consistently (e.g., mono mix) only after examining channel asymmetry.
- STFT: start with ~25 ms windows and ~10 ms hop; implement with dimensions derived from sample rate.
- Guard against silence using a conservative, deterministic energy-based mask. Retain a full-clip comparison: unvoiced consonants/fricatives carry high-frequency cues and an aggressive VAD can delete them.
- For CNN patches, choose crop length based on the observed duration distribution; do not truncate every example blindly to a hard-coded number of seconds.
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

**Goal:** release-ready, reproducible audio/ML pipeline even if WAVs are still unavailable.

- [ ] Read all rules; clarify the conflicting 'two vs three final submissions' wording and whether third-party data/AI uploads are permitted.
- [ ] Confirm Kaggle account displays full legal name; calendar the end and report deadline.
- [ ] Create a clean Python environment and pin dependencies (`numpy`, `scipy`, `soundfile`, `librosa` or `torchaudio`, `scikit-learn`, `catboost`, `torch`, `pandas`).
- [ ] Build original `.py` modules for metadata parsing, audio reading, feature extraction, metrics, reproducible splits, training, inference, and CSV export.
- [ ] Make a strict `validate_submission()` function: columns exactly `name,label`; 3,000 rows; same unique names as template; labels in `{0,1}`; no missing values; preserve template order.
- [ ] Build unit tests with tiny synthetic arrays **for software correctness only**, never as training data; check input dimensions, NaN/inf handling, malformed audio, fixed seeds, and deterministic order.
- [ ] Store all model runs in an experiment ledger and make every run export a machine-readable confusion matrix, predictions, config, elapsed time, and metrics.
- [ ] Prepare the report outline and model-experiment table now.
- [ ] Review the MFCC and Mel tutorial, and read the linked acoustic papers for feature hypotheses.

**Gate when WAV files arrive:** Within the first 48 hours, compute sample rates, durations, class balance, clipping/silence, frequency plots, and duplicates; then lock the initial feature recipe. Don't begin CNN training before checking whether the audio is consistent.

**Definition of done:** Run a fake end-to-end inference pass on array fixtures and export a structurally valid 3,000-row CSV; no predictions presented as meaningful.

### WEEK 2 — 30 Nov–6 Dec · Strong classical baselines

**Goal:** obtain a defensible internal-CV leaderboard with minimal compute.

- [ ] Load train and validation metadata with correct header behavior (train/validation metadata appear to be headerless; check the actual files).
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

## 5. If the WAVs arrive late: release-relative fallback

| Time from complete dataset release | Mandatory output |
|---|---|
| T+0 to T+48h | Audit + clean data loader + validation-majority baseline + simple MFCC features |
| T+2 to T+4 days | RBF SVM + k-NN control + CatBoost challenger; 3-fold CV and results table |
| T+4 to T+7 days | One CNN architecture, train-only early stopping, official validation evaluation |
| T+7 to T+9 days | GMM only if time remains; limited blend + final submission |
| Final 48h before 21 Dec | Freeze; no novel approaches |

If data arrive fewer than ~6 days before deadline, prioritize **SVM + CatBoost** (two distinct models satisfy the formal requirement); train the CNN only if enough time remains for trustworthy assessment. The scientific write-up and correct packaging are essential for the grade, not optional polish.

## 6. Experiment registry — append exactly one row per run

Suggested CSV header (plain text; keep registry outside submission ZIP):

```text
run_id,date,split_strategy,feature_version,preprocess_version,model,hyperparams,seed,cv_acc_mean,cv_acc_std,official_val_acc,official_val_precision,official_val_recall,official_val_f1,elapsed_min,artifact_hash,decision,notes
```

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

Keep the official validation result `TBD` until you actually run that model on the supplied validation labels. Never invent or backfill an unrun configuration.

## 7. Repository organization (developer-first; competition-compliant output)

Development environment (outside the final deliverable):

```text
speech-mask-project/
  project_details.txt
  sample_submission.txt
  data/                        # train/validation/test WAVs; PRIVATE, never ZIP
  artifacts/                   # predictions, logs, cached features; never ZIP
  experiments.csv
  GAMEPLAN.md
  working_src/                 # local implementation; final ZIP will be flat
    audio_io.py
    features.py
    split_eval.py
    train_classical.py
    train_cnn.py
    train_gmm.py
    predict.py
    validate_submission.py
  deliverable/
    P1_FAMILY_FIRST_GROUP/
      audio_io.py
      features.py
      split_eval.py
      train_classical.py
      train_cnn.py
      train_gmm.py
      predict.py
      validate_submission.py
      P1_FAMILY_FIRST_GROUP.pdf
```

Final ZIP should contain only the compliant `P1_FAMILY_FIRST_GROUP/` folder; all Python files at that one level. If imports depend on data paths, read them from parameters or relative paths; do not assume the professor has your directory structure. Pin dependency versions in the report or a permitted accompanying file only if the instructor allows it.

### The function interfaces worth designing now

```text
read_metadata(path, labeled: bool) -> list[Example]
load_wav(path) -> (waveform, sample_rate)
extract_clip_features(waveform, sr, config) -> 1D vector
extract_logmel(waveform, sr, config) -> 2D time-frequency tensor
make_cv_splits(y, groups=None, seed=42) -> split indices
fit_evaluate(model_spec, features, labels, split) -> metrics + predictions
evaluate_binary(y_true, y_pred) -> accuracy/precision/recall/F1/confusion
predict_utterance(model, wav_path) -> class-1 score
export_submission(template, predictions, output_csv) -> checked CSV
```

These are interface *specifications*, not copied web source code. Your implementation must be original and properly documented.

## 8. Final selection: accuracy, stability, complementarity

Keep **one strong standalone model** as a safety candidate, and a **second independently justified candidate** (e.g., CNN or calibrated SVM+CNN blend). Don't pick them merely by their top public scores: ~900 examples may be too noisy for close comparisons. Use the 1,000-label supplied validation set and train-only cross-validation to choose reliably.

**Win condition:** finish with a strong private-set strategy, clean experiments that support each choice, and a grade-compliant, reproducible ZIP. High leaderboard placement is not guaranteed by any pre-data plan; the difference will come from careful measurements once WAVs are released.

---

**Free YouTube learning references verified November 2026:**

1. KNN: https://www.youtube.com/watch?v=Nz73vXn5afE
2. SVM: https://www.youtube.com/watch?v=FB5EdxAGxQg
3. CatBoost: https://www.youtube.com/watch?v=IPu9AAFys54
4. PyTorch audio CNN: https://www.youtube.com/watch?v=SQ1iIKs190Q
5. GMM: https://www.youtube.com/watch?v=oHYhMG0wZOw
6. Mel spectrograms: https://www.youtube.com/watch?v=lhF_RVa7DLE
7. MFCCs with librosa: https://www.youtube.com/watch?v=U5xC__HZxM8
