# DSIA — Audio and Acoustics ML Training

## Objective
Build an end-to-end, reproducible environmental audio classification project, from raw recordings and metadata to evaluated ML models and a measured real-time inference demonstration. The emphasis is on Data Science skills that complement senior DSP/embedded engineering experience, with industrial acoustics R&D as the professional target.

## Roadmap (proposed, 4–6 hours per week)

| Week | Topic | Practical deliverable |
|---|---|---|
| 1 | Data acquisition, exploration and cleaning | Metadata and audio quality audit |
| 2 | Labels and train/validation/test partitions | Reproducible, source-disjoint splits |
| 3 | Acoustic features | Feature extraction pipeline and feature table |
| 4 | Classical ML with scikit-learn | Baseline classifier and evaluation |
| 5 | PyTorch | CNN on time-frequency representations |
| 6 | Metrics, overfitting and robustness | Error analysis and generalization report |
| 7 | Optimization | Profiling, ONNX export and quantization experiments |
| 8 | Deployment | C++ inference demonstration and latency measurements |

## Environment and repository
Repository: https://github.com/alexis-rigaud/dsia

On 2026-12-10, the learner chose plain Python scripts in VS Code, run from the repository root. Current exercise: `scripts/ex8.py`, a complete first full-training run, following the layer-by-layer and one-example training work in `scripts/ex6.py`. Partitions are established in `scripts/ex7.py`. Introduce one manageable exercise at a time; the learner explicitly requested a slow pace, then authorized the full training script. Earlier notebook work is preserved in `notebooks/01_dataset_exploration.ipynb`. Verified interpreter: `/home/arigaud/miniconda3/bin/python` (Python 3.12.9, Conda `base`), PyTorch 2.6.0+cpu, librosa 1.0.1. CUDA is unavailable on the current machine. Conda environment `dsia` was suggested but has not been verified.

Dataset: ESC-50, https://github.com/karolpiczak/ESC-50

Local metadata was verified present on 2026-12-10 at `data/raw/ESC-50-master/meta/esc50.csv` from the repository root. Recordings are expected in `audio/` beneath the dataset directory. The notebook uses `../data/raw/ESC-50-master`, relative to `notebooks/`; verify the live kernel's working directory before running. Raw data should remain outside Git. Suggested download, if needed:

```bash
mkdir -p data/raw
curl -L --fail https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip -o data/raw/ESC-50.zip
unzip data/raw/ESC-50.zip -d data/raw/
```

## Week 1 — Current progress

- [x] Development workflow selected (VS Code).
- [x] Dataset acquired and metadata loaded.
- [x] DataFrame dimensions, types and non-null counts inspected.
- [x] Source recording counts and distribution computed.
- [x] Verify duplicate rows, duplicate filenames and label consistency.
- [x] Verify fold counts and source-level separation (four source IDs cross official folds; source-disjoint holdout partitions established below).
- [ ] Verify all referenced WAV files exist and are readable.
- [ ] Audit acoustic signal quality and document cleaning decisions.

### Confirmed results (learner's actual outputs)

`df.shape = (2000, 7)`; 50 classes; 1,524 distinct original recordings. All seven metadata columns have 2,000 non-null entries. Columns: `filename` (object), `fold` (int64), `target` (int64), `category` (object), `esc10` (bool), `src_file` (int64), `take` (object).

```python
source_counts = df.groupby("src_file").size()
source_distribution = source_counts.value_counts().sort_index()
```

| Samples per source | Number of sources |
|---:|---:|
| 1 | 1205 |
| 2 | 230 |
| 3 | 51 |
| 4 | 23 |
| 5 | 8 |
| 6 | 2 |
| 7 | 2 |
| 8 | 3 |

Mean samples per source: 1.312336; sample standard deviation: 0.764154; min 1, max 8; quartiles all 1. Single-sample sources: 1,205 (79.1%); multiple-sample sources: 319 (20.9%), contributing 795 samples (39.75% of all samples). These excerpts may be correlated. Source grouping is essential to prevent leakage across partitions.

### Exercise 1 — CSV loading confirmed

The learner requested a fresh start with plain scripts. The basic `filename -> category` relationship and DataFrame versus Series have been explained. The learner ran `p scripts/ex1.py` from the repository root in Conda `base` and supplied five filename/category rows: dog, chirping_birds, vacuum_cleaner, vacuum_cleaner, thunderstorm. This confirms CSV loading and column selection/display; no WAV audio has been loaded by this exercise.

### Class counts — confirmed

The learner supplied the full output of `df["category"].value_counts()`: all 50 sound classes contain 40 clips each, accounting for 2,000 rows. The dataset is balanced by class count. The output is a Series named `count` with `int64` counts. This check does not establish file uniqueness or audio integrity.

### Exercise 2 — dog filtering confirmed

The learner implemented `dog_clips = df[df["category"] == "dog"]` in `scripts/ex2.py` and supplied output showing five dog rows and `Number of dog clips: 40`. Filtering is confirmed. Original row indices (0, 14, 157, 158, 170) are preserved.

### Display versus stored rows — understood

The learner confirmed understanding that `head()` displays only the first five rows while `dog_clips` contains 40 rows, each referencing one WAV clip. Inspection of `scripts/ex2.py` confirms an additional print expression without `.head()`; its runtime output has not been supplied.

### Retrieve one filename — implemented

The learner reported "done"; inspection confirms `filename = dog_clips["filename"].iloc[0]` and `print(filename)` in `scripts/ex2.py`. Explained zero-based positional selection and the resulting string. No printed filename was supplied, so its runtime value has not been independently confirmed.

### Exercise 3 — one WAV loaded

SoundFile 0.13.1 imports successfully in the agent terminal's `/home/arigaud/miniconda3/bin/python`. The learner implemented WAV loading in `scripts/ex3.py`, selecting the first dog filename, constructing its path with `Path`, and calling `samples, sample_rate = sf.read(audio_path)`. Learner output confirms `samples.shape == (220500,)` and `sample_rate == 44100`: a one-dimensional mono waveform with 220,500 samples and duration 5 seconds. These results concern one WAV only; no dataset-wide audio audit has been run.

### Waveform plot — learner observations

Inspection confirms `scripts/ex3.py` constructs `time = np.arange(len(samples)) / sample_rate` and plots the waveform with labelled axes, filename title and a faint grid. The learner reported approximate event onset 2.25 s, end 2.55 s and maximum at 2.35 s. These are learner visual estimates, not independently measured boundaries or a verified numerical peak. Their estimated event duration is 0.30 s.

### Manual interval extraction — skipped by learner

The learner explicitly chose to skip manual interval extraction and asked about automation. No extraction was implemented or run. Use the complete labelled WAV as the initial unit of analysis; automatic event segmentation is optional later work. Avoid requiring hand-selected onset/offset times.

### Exercise 4 — whole-clip measurements confirmed

The learner implemented whole-clip measurements in `scripts/ex4.py`, selecting the first dog recording. Learner output confirms duration 5.0 s, RMS 0.04152475547692333 and absolute peak 0.99884033203125. Inspection confirms duration uses `samples.shape[0] / sample_rate`, RMS uses `np.sqrt(np.mean(samples ** 2))` and peak uses `np.max(np.abs(samples))`. These are learner-reported results for one WAV, not an agent-run dataset audit. RMS and peak are introductory measurements, not assumed sufficient for sound classification.

### Exercise 5 — batch measurements confirmed by learner

The learner supplied successful `scripts/ex5.py` output: a five-row preview with duration/RMS/peak and table shape `(2000, 10)`. Inspection confirms the loop visits `df.iterrows()`, loading every metadata row and retaining all original columns through `df.copy()`. The earlier `dog_clips` and `filename` assignments remain in the script but are unused by this loop. This supports completion of the learner's all-file measurement run, not a full integrity audit; only the first five measurements were supplied. No checks for nonfinite values, empty files, uniqueness, all-file sample rates or channels have been run by the agent.

### Batch-output clarification

The learner asked whether the output was strange without specifying a value. Explain that the loop includes all classes, `.head()` previews five rows, and ten columns means seven metadata plus three measurements. The agent independently read only `1-100210-A-36.wav` and `1-100210-B-36.wav`: both are PCM_16, mono, 220,500 samples at 44,100 Hz, with minimum -1.0 and maximum 0.999969482421875. They contain respectively 3 and 15 samples equal to -1.0, explaining their exact absolute peaks of 1.0. Full-scale hits alone do not prove clipping. Resolve the learner's concern before introducing a new exercise; next audit step can summarize duration/RMS/peak across the complete table. Preserve raw recordings and official fold/source identifiers for later evaluation.

### Exercise 5 — dog-only batch measurements confirmed

The learner clarified that Exercise 5 should process only dog clips. The earlier full-dataset loop exceeded the intended exercise scope. The agent changed only `features = dog_clips.copy()` and `for index, row in dog_clips.iterrows():` in `scripts/ex5.py`. Running `python scripts/ex5.py` succeeded with a dog-only preview and table shape `(40, 10)`. The terminal emitted a Matplotlib cache-directory warning from its existing unused import; the script completed successfully using a temporary cache. Current exercise scope is the 40 dog WAVs. Next: interpret or summarize their duration/RMS/peak measurements; expand to other classes when the learner is ready.

The learner subsequently supplied the corrected script's output and confirmed it works: five dog rows shown, table shape `(40, 10)`. Inspection confirms the unused first-filename assignment has been removed. The distinction between selecting one filename with `.iloc[0]` and iterating all filtered rows has been explained.

### Dog-only summary — confirmed by learner

The learner supplied `describe()` output for all 40 dog clips:

| Statistic | duration_s | rms | peak |
|---|---:|---:|---:|
| count | 40 | 40 | 40 |
| mean | 5.0 | 0.109792 | 0.846333 |
| std | 0.0 | 0.070540 | 0.157095 |
| min | 5.0 | 0.020479 | 0.345764 |
| 25% | 5.0 | 0.071277 | 0.800758 |
| 50% | 5.0 | 0.091907 | 0.907196 |
| 75% | 5.0 | 0.123982 | 0.955757 |
| max | 5.0 | 0.338713 | 1.000000 |

All measured durations are 5 s. RMS varies substantially despite the shared label; its mean exceeds its median. These are digital whole-clip amplitudes, not calibrated sound levels. Avoid assigning the variation to a particular cause before inspecting recordings.

### RMS extremes — identified by learner

The learner implemented `idxmin()`/`idxmax()` and `.loc` in `scripts/ex5.py` and supplied:

| Original row index | filename | rms | peak |
|---:|---|---:|---:|
| 1097 | 3-170015-A-0.wav | 0.020479 | 0.470947 |
| 954 | 3-144028-A-0.wav | 0.338713 | 1.000000 |

The indices are original CSV row labels, not positions in the dog-only table. These values identify whole-clip digital-amplitude extremes; no cause for the difference has been established.

### Waveform comparison — learner interpretation

Inspection confirms `scripts/ex5.py` contains a two-panel waveform plot with shared axes for the selected RMS extremes. The learner reported that the lower-RMS recording shows both smaller amplitudes and more quiet time. This is learner visual interpretation; the agent has not independently viewed the comparison plot or quantified active duration. Whole-clip RMS therefore reflects more than event amplitude and should not be assumed an invariant class signature. No normalization or exclusion decision has been made.

### Basic dog feature-table integrity — confirmed

The learner supplied zero duplicate filenames and zero missing values in `duration_s`, `rms` and `peak`. These results apply to the 40 dog clips only. Explained `duplicated()`, `isna()` and Boolean summation. These checks do not establish all signal-integrity conditions, uniqueness across the whole dataset or absence of infinite values.

### Source/fold separation in the dog subset — confirmed

The learner supplied `Sources spanning multiple folds: 0` from `features.groupby("src_file")["fold"].nunique()`. Inspection confirms the check is present in `scripts/ex5.py`. Each represented dog source belongs to one fold; this result applies only to the 40 dog clips, not the complete dataset. Explained grouping rows by original recording and counting distinct fold IDs. Full-dataset metadata checks remain below.

### Dog feature-table export — verified

Inspection confirms `features.to_csv("data/processed/dog_features.csv", index=False)` in `scripts/ex5.py`. The agent read the exported CSV and verified shape `(40, 10)` and sole category `dog`. This is the first reusable dog-only feature-table artifact. Raw audio remains the source for time-frequency neural-network inputs.

### Neural-classifier direction — agreed

The learner requested moving toward NN training and asked whether labelled audio needs preprocessing. Explain the pipeline before introducing another script: choose multiple sound classes, define train/validation/test partitions from official folds, enforce consistent waveform format, compute a fixed log-mel representation, fit any dataset-level normalization on training examples only, and form tensors plus integer labels. Current CSV measurements are an audit artifact; propose log-mel spectrograms as the input to a small CNN while acknowledging that raw-waveform models are possible. Dog-only examples cannot teach a conventional multiclass classifier to distinguish dogs from other sounds. Class scope remains undecided; do not silently broaden the current dog-only scripts. A proposed initial split is folds 1-3 training, 4 validation, 5 held-out test, subject to complete source/fold checks for the chosen classes. Next manageable exercise: generate and inspect one log-mel spectrogram from an existing WAV; no spectrogram preprocessing or NN training has been implemented or run. Avoid automatic peak normalization, denoising or silence removal without an explicit design rationale. A classical baseline may remain useful, but do not insist on the original roadmap order when the learner wants to discuss NN preparation.

### Exercise 6 — one log-mel spectrogram

The learner confirmed the deep-learning direction and asked to proceed. The agent created `scripts/ex6.py` to read the first dog WAV as float32, retain its 44,100 Hz sample rate, compute a power mel spectrogram (`n_fft=2048`, `hop_length=512`, `n_mels=64`, `power=2.0`, `center=True`), and convert to dB with `ref=1.0`, `top_db=None`. Librosa's numerical floor remains at its default; no peak normalization or learned dataset standardization is applied. The script prints filename, sample rate and shape, then displays a labelled time-frequency plot. Librosa 1.0.1 is installed in the verified Python environment.

Agent validation: ran the script headlessly, verified shape `(64, 431)`, all finite entries, and range -100.0 to approximately 25.669727 dB relative to power 1.0. Saved a temporary validation figure at `/tmp/dsia-ex6-log-mel.png` and visually inspected it; the event is visible near 2.25-2.55 s. Learner execution and interpretation are pending. Explain the 64 mel-band rows and 431 time-frame columns, 2048-sample FFT frames and 512-sample hop. Ask the learner to run `python scripts/ex6.py` and identify the frequency region with most event energy. The numeric array is the future CNN input. Class scope, dataset splits, learned normalization and neural training remain unimplemented; keep prior dog-only scripts unchanged.

The learner answered "center freq", interpreted as strongest energy in the middle-frequency region. This is consistent with the previously inspected plot, roughly 500 Hz-3 kHz; this approximate visual range is not a measured spectral centroid. Learner terminal output for Exercise 6 has not been supplied.

### Spectrogram tensor — confirmed by learner

The agent verified that PyTorch 2.6.0+cpu imports in the active terminal environment. Inspection confirms `torch.from_numpy(log_mel)` and two `unsqueeze(0)` calls in `scripts/ex6.py`. The learner supplied `CNN input shape: torch.Size([1, 1, 64, 431])`, confirming conversion: batch, channel, mel band, time frame. Explained tensors, shared NumPy storage and inserting singleton dimensions. No CNN has been constructed or trained.

### Classifier scope — full ESC-50

The learner explicitly chose full ESC-50: 50 classes, with original integer target IDs 0-49. The previous dog-only scripts remain unchanged. The CNN will need 50 output scores. Fit dataset-level normalization on training examples only; no network or training results exist yet.

### Full-dataset metadata audit — agent verified

Agent inspection of the local CSV confirms 2,000 rows, seven columns, no missing metadata, no duplicate rows or filenames, 400 clips per fold, 40 clips per class, eight clips per fold/class, and a one-to-one target/category mapping with target IDs 0-49. Filename fold prefixes match metadata fold values.

Contrary to the expected zero crossing-source count and the README's general statement, four source IDs span official folds (nine clips total):

| Source ID | Folds | Classes |
|---:|---|---|
| 131943 | 2, 3 | clock_tick, clock_alarm |
| 134049 | 2, 3 | hen, rooster |
| 209698 | 4, 5 | clock_alarm, clock_tick |
| 234879 | 4, 5 | hen, rooster |

Sources spanning folds 2 and 3 remain entirely inside training for our selected holdout split. The two sources spanning folds 4 and 5 would cross validation/test boundaries. The dog-only zero result remains correct; do not generalize it to all classes.

### Exercise 7 — holdout partitions created and agent verified

Created `scripts/ex7.py`: retain original fold metadata, assign folds 1-3 to training, fold 4 to validation and fold 5 to test. Keep test fold 5 intact; flag two validation rows whose source IDs occur in test as `split=excluded`: `4-209698-A-37.wav` (clock_alarm) and `4-234879-A-6.wav` (hen). Both entries remain in the saved manifest and all raw data are preserved. This is a documented custom holdout experiment, not an official five-fold benchmark result.

Agent ran the script successfully: training 1,200 clips, validation 398, test 400; each partition contains all 50 classes, and their source sets are pairwise disjoint. Saved `data/processed/esc50_splits.csv` with all 2,000 metadata rows plus a split column (two rows excluded from model use). Assertions check represented classes and source separation. This audit concerns metadata; full signal-integrity checks remain incomplete.

### Partition roles — understood by learner

The learner confirmed understanding after discussion: training uses folds 1-3, validation uses fold 4 with two entries excluded, test uses all of fold 5. The excluded entries themselves are in fold 4; related source IDs occur in fold 5. The overlap concerns validation/test independence, not direct training/test reuse. Excluding two validation entries is our conservative split-design choice rather than a prerequisite for optimization.

### CNN draft — agent created ahead of learner pace

Before the learner interrupted, the agent created and ran `scripts/ex8.py`: one training example, the same log-mel transform, a seeded small `nn.Sequential` CNN (two convolutions, ReLUs, pooling, flattening and a 50-output linear layer). Agent output confirmed input `[1, 1, 64, 431]`, output `[1, 50]`, and 2,098 trainable parameters. Only a forward pass was run; weights remain untrained. The learner explicitly requested proceeding step by step. Retain the file, but do not assume the learner understands or has run this complete model. Avoid adding further whole-model or training code until the individual steps are explained.

### One convolution — confirmed by learner

Inspection confirms `conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)` and `y = conv(x)` in `scripts/ex6.py`. Learner output confirms `After convolution: torch.Size([1, 8, 64, 431])`: one example, eight feature maps, unchanged mel/time dimensions. The layer has randomly initialized trainable coefficients; no training has run.

### ReLU activation — confirmed by learner

The learner supplied convolution and ReLU shapes `[1, 8, 64, 431]` and ReLU minimum 0.0. Inspection confirms the ReLU code in `scripts/ex6.py`; the learner has commented out the earlier plot. Explained elementwise `max(0, value)` and `.item()` scalar extraction. This confirms the forward operation only; no weights have been trained.

### Max pooling — confirmed by learner

The learner supplied `After pooling: torch.Size([1, 8, 32, 215])`; inspection confirms `nn.MaxPool2d(kernel_size=2)` and `p = pool(z)` in `scripts/ex6.py`. Explained local maxima, default stride two, no trainable weights and rounding down the odd time dimension. No training has run.

### Second convolution — confirmed by learner

The learner supplied `After second convolution: torch.Size([1, 16, 32, 215])` and `Filter weights: torch.Size([16, 8, 3, 3])`. Inspection confirms the layer and readouts in `scripts/ex6.py`. Explained combining eight input feature maps into sixteen output maps with a 3-by-3 kernel per input/output pair. This layer has 1,152 kernel coefficients plus 16 biases by default; weights remain untrained.

### Global average pooling — confirmed by learner

The learner supplied `After average pooling: torch.Size([1, 16, 1, 1])`. Inspection confirms the second ReLU and global average pooling in `scripts/ex6.py`. Explained one average per feature map, requested output size and loss of precise time/frequency position. No trainable parameters are added by pooling; no training has run.

### Flattening — confirmed by learner

The learner supplied `Feature vector shape: torch.Size([1, 16])`; inspection confirms `nn.Flatten()` and `features = flatten(pooled)` in `scripts/ex6.py`. Explained preserving the batch axis, combining remaining axes and leaving values unchanged. No trainable parameters are added by reshaping.

### Linear classifier — confirmed by learner

The learner confirmed output shape `[1, 50]`. Inspection confirms `classifier = nn.Linear(16, 50)` and `logits = classifier(features)` in `scripts/ex6.py`. Explained raw class scores, target IDs 0-49, weighted sums plus biases and the classifier's 850 parameters. The step-by-step forward pass is complete; no weights have been trained.

### Exercise 6 — forward pass and loss complete, agent verified

The learner requested finishing `scripts/ex6.py`. The agent added only reproducible initialization (`torch.manual_seed(0)` before creating the first convolution) and cross-entropy after the existing logits. Target is read from the selected first dog metadata row as a one-element `torch.long` tensor. `nn.CrossEntropyLoss()` receives logits and the integer target directly. Existing code, layer-by-layer outputs and commented plot remain intact.

Agent ran the complete script headlessly in the verified environment. All prior tensor shapes match learner results; target class is 0 and cross-entropy loss is 0.7319671511650085. This is a single untrained example with fixed random initialization, not validation accuracy or a training outcome. No backward pass, optimizer step or learned normalization has been added. Exercise 6 now demonstrates WAV -> log-mel -> CNN -> 50 logits -> scalar loss. Learner execution/interpretation of the new loss remains pending.

### Backward pass — confirmed by learner

The learner supplied classifier gradient shape `[50, 16]` and first-convolution gradient shape `[8, 1, 3, 3]`. Inspection confirms `loss.backward()` and gradient readouts in `scripts/ex6.py`. Explained one derivative per weight and automatic chain-rule propagation. This establishes derivative tensors, not nonzero/finite values for every parameter or any weight update; the agent has not independently run the backward pass.

### One SGD update — implemented by learner and agent verified

Inspection confirms the learner added parameters from conv/conv2/classifier (weights and biases), SGD at lr=0.001, a detached classifier-weight snapshot and one optimizer step in `scripts/ex6.py`. The agent ran the current script successfully: pre-update loss 0.7319671511650085, expected gradient shapes, largest absolute classifier-weight change 0.03242561221122742. This verifies an actual weight update on the first dog WAV, `1-100032-A-0.wav`, target 0, from fold 1. No updated loss has been computed yet.

### Single-example training scope — clarified

The learner asked whether `ex6.py` uses real data or just defines architecture. Explain that it does both: loads one real 5-second dog WAV via `.iloc[0]` and SoundFile, computes its log-mel tensor, creates the CNN, performs forward/loss/backward and one SGD update. It does not iterate over all dog clips or the 1,200 training examples yet. Each script run creates fresh seed-0 weights; updates are not saved or accumulated across invocations. The architecture has 50 outputs, but this exercise uses one labelled example to understand training mechanics, not to establish a useful 50-class model.

Explained a training step versus an epoch and that weights are reinitialized on each invocation of `ex6.py`. The learner then explicitly requested full training in `ex8.py`, advancing beyond the proposed single-example updated-loss comparison. Keep `ex6.py` as the original single-example exercise.

### Exercise 8 — full training implemented and agent run complete

Replaced the earlier `scripts/ex8.py` forward-pass draft with a self-contained training script, preserving the same 2,098-parameter CNN architecture. Uses the existing source-disjoint manifest: 1,200 training clips, 398 validation clips, 400 test clips held out, two records excluded. All 50 classes are represented. Training/validation WAVs are checked for mono, 44,100 Hz, 220,500 samples and finite samples/features. All selected 1,598 clips passed. Log-mel settings match Exercise 6; features are computed once into RAM. No test audio was loaded by this training or its checkpoint verification.

Fits one scalar normalization mean/std over training spectrogram values only: mean -35.88798141479492, population std 31.94254493713379. Reuses these on validation and stores them in the checkpoint for future inference. Configuration: seed 0, deterministic PyTorch operations, four CPU threads, shuffled batches of 32, Adam lr 0.001, 20 epochs. Adam replaces the illustrative one-step SGD optimizer used in Exercise 6. The training loop clears gradients before each batch's forward/loss/backward/update. Validation uses eval mode and no gradients. Training epoch metrics are averages over batches while weights change; validation is measured on the end-of-epoch model. Epoch losses are weighted by batch size, including partial last batches.

Agent completed all 20 epochs (760 optimizer updates). Epoch computation total: 125.70909089129418 s, plus approximately 23 s initial preprocessing. Final online training loss 3.4009617519378663, training accuracy 0.0683333333333333. Checkpoint chosen by lowest validation loss: epoch 20, validation loss 3.396999434610108, accuracy 36/398 = 0.09045226130653267 (9.05%). The highest observed validation accuracy was at epoch 19 (42/398, about 10.55%); it was not the selected checkpoint because its validation loss was higher. Uniform random choice among 50 labels has expected accuracy 2%. Treat this as a modest first baseline, not a strong classifier or an official five-fold benchmark.

Artifacts: `models/esc50_cnn.pt` (weights, normalization, preprocessing settings, class names, seed, epoch, metrics, manifest hash and configuration), `reports/ex8_history.csv` (all 20 epochs), `reports/ex8_learning_curves.png`. Model files and raw/processed data are already ignored by Git. No dependencies were installed and no changes were committed. Script reruns start fresh; resume training is not implemented.

Verification: reloaded the checkpoint with `weights_only=True`, checked the manifest hash and best epoch against the history, recomputed all validation spectrograms, and reproduced the saved loss (within 1e-6) and exact accuracy. History numeric fields are finite. Visually inspected the saved learning curves: training and validation losses decline together; accuracies remain modest. Test recordings remain held out.

### First-run diagnosis — agent measured fixed-checkpoint training fit

The learner observed that accuracy is poor. Agent rechecked the current history (same metrics as the first run, changed timing values suggest a subsequent invocation) and evaluated the saved epoch-20 checkpoint on all 1,200 training clips with the saved normalization, in eval/no-grad mode. Fixed-model training loss is 3.388867422739665 and accuracy is 101/1200 = 0.08416666666666667 (8.42%). Validation remains loss 3.396999434610108, accuracy 36/398 (9.05%). This fixed-model score differs from the 6.83% training accuracy logged during epoch 20 because that log combines batches evaluated as weights change.

Both fixed-model training and validation accuracies are low. Both loss curves continue declining at epoch 20; there is no widening loss gap in the observed run. This suggests investigating training duration or limited capacity rather than assuming ordinary overfitting. The 2,098-parameter architecture is intentionally small, but a specific cause has not been demonstrated. Do not promise that merely increasing epochs or capacity will solve it. No model or hyperparameter changes were made during this diagnostic, and test audio remains held out.

### Exercise 8 cleanup — agent verified

At the learner's request, simplified `scripts/ex8.py` from 228 to 173 lines. Removed timing, detailed preprocessing progress, plot generation, extra checkpoint bookkeeping (manifest hash, library versions and duplicated configuration), and duplicate metadata audits already performed in Exercise 7. Kept the explicit training loop, unchanged CNN and hyperparameters, source-separation assertions, WAV/feature checks, train-only normalization, validation without gradients, best-validation-loss checkpoint and per-epoch CSV history. Checkpoints retain weights, normalization, preprocessing settings, class names, epoch and validation metrics. Future CSV files omit the timing column; the script no longer updates the learning-curve PNG.

Verification: ran one complete epoch on all 1,200 training and 398 validation clips with outputs redirected to a temporary directory. All four loss/accuracy metrics match the original run's first epoch within 1e-7. Reloaded the simplified checkpoint with `weights_only=True` and reproduced its validation metrics; normalization matches the original values. SHA-256 checks confirmed the existing 20-epoch checkpoint, history and plot are unchanged. No test audio was loaded. `EPOCHS` remains 20; no longer experiment has run.

### CNN v2 — architecture implemented and smoke checked

The learner chose changing the CNN before the previously proposed 100-epoch experiment and asked about Keras/deep-learning techniques. Keep PyTorch and explain that Keras is another model-building API; convolution blocks and batch normalization are techniques available in both. Updated only the architecture and experiment output identification in `scripts/ex8.py`. CNN v2 uses three explicit Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d(2) blocks with 16, 32 and 64 filters, then global average pooling, flatten and Linear(64, 50). Convolutions retain 3x3 kernels/padding 1 and omit redundant biases before batch normalization. Parameter count increases from 2,098 to 26,658. Input representation, splits, train-only normalization, seed, batch size, Adam learning rate and 20 epochs remain unchanged. This compares a combined architecture change (depth, width, pooling and normalization); it cannot isolate each component's effect.

New outputs are `models/esc50_cnn_v2.pt` and `reports/ex8_v2_history.csv`; the checkpoint records `architecture="cnn_v2"`. Existing baseline checkpoint/history/plot are preserved. Baseline weights require their original architecture and cannot be loaded into the new `make_model()`.

Agent verified the active interpreter `/home/arigaud/miniconda3/bin/python` with PyTorch 2.6.0+cpu. Smoke check used four real training clips and four validation clips, with normalization fitted only on those four training clips for the check. Pooling output shapes were `[4,16,32,215]`, `[4,32,16,107]` and `[4,64,8,53]`, followed by logits `[4,50]`. Verified finite outputs and gradients, an Adam weight update, unchanged batch-normalization running statistics during validation, and exact eval-logit reproduction after a weights-only checkpoint round trip in a temporary directory. SHA-256 checks confirmed baseline artifacts are unchanged. No v2 training artifacts were written, no complete epoch or full experiment ran, and no test audio was loaded. Accuracy improvement remains unmeasured.

### Exercise 9 — Keras translation implemented and agent verified

The learner explicitly requested translating Exercise 8 into `scripts/ex9.py` using Keras and continuing from there. Exercise 9 is now the course starting point. Preserved `ex8.py` and all existing model/report artifacts. Keras was absent from the Conda base interpreter, so created an ignored repository-local `.venv` with `--system-site-packages` using `/home/arigaud/miniconda3/bin/python`. Installed Keras 3.16.0 and its missing dependencies there, reusing existing PyTorch 2.6.0+cpu and audio libraries. `requirements-keras.txt` pins the Keras addition; the existing environment freeze remains unchanged. This uses the Keras API with its PyTorch compute backend, configured before importing Keras. No TensorFlow installation is needed for this exercise. Official setup reference: https://keras.io/getting_started/.

Exercise 9 keeps the same log-mel settings, source-disjoint partitions, 16/32/64-filter convolution blocks, 26,658 trainable parameters, 50 logits, seed 0, batch size 32, Adam lr 0.001 and 20-epoch setting. Arrays use channels-last `[clips,64,431,1]`. Fits scalar input mean/variance on training clips only and embeds them in a fixed Keras `Normalization` layer so saved models accept unnormalized log-mel inputs. Scalar statistics use NumPy float64 accumulation. BatchNormalization momentum 0.9 and epsilon 1e-5 align with the nominal Exercise 8 settings; Adam epsilon is explicitly 1e-8. Framework initialization, shuffling and batch-normalization variance updates can differ, so this is not a promise of identical training trajectories.

`model.compile()` configures Adam, `SparseCategoricalCrossentropy(from_logits=True)` and sparse accuracy. `model.fit()` handles forward/backward/update and validation automatically. ModelCheckpoint saves the lowest-validation-loss full model (including normalization and optimizer state) to `models/esc50_keras.keras`. Class mapping and WAV/log-mel settings are saved separately in `models/esc50_keras_metadata.json`. CSVLogger writes `reports/ex9_history.csv` with Keras columns `epoch`, `loss`, `accuracy`, `val_loss`, `val_accuracy`; its epoch indices start at zero. No test WAVs are loaded. The script starts a fresh model on each invocation; automatic resume is not implemented.

Verification: two real training clips produced exactly identical spectrograms/labels across ex8/ex9 after axis transposition. Transferred convolution, batch-normalization and classifier weights from PyTorch to Keras and compared eval logits with fixed identical normalization: maximum absolute difference 5.960464477539063e-08, within tolerance 1e-6. Verified 26,658 trainable parameters (plus 224 non-trainable batch-normalization statistics). Then ran one complete epoch on all 1,200 training and 398 validation clips, redirecting model/metadata/history to a temporary directory. Completed 38 Adam updates in about 28 seconds, excluding preprocessing. Validation loss 3.7327868938446045 and accuracy 19/398 = 0.0477386936545372. This is a one-epoch integration check, not a 20-epoch performance comparison. Saved normalization mean -35.887982082865534 and variance 1020.326156258895. Reloaded the `.keras` checkpoint and reproduced validation metrics, checked optimizer iteration count, metadata/class mapping and frozen BatchNormalization statistics during validation. Hashes confirmed ex8 and all existing model/report artifacts unchanged. Temporary outputs were removed; no full 20-epoch Keras experiment has run.

### OpenCL trial — host GPU training verified, optional runner added

The learner explicitly requested trying OpenCL on the Intel UHD 620. Initial sandbox `clinfo -l` returned no devices; repeating with host access found platform `Intel(R) OpenCL Graphics`, device `Intel(R) UHD Graphics 620`. Hardware visibility must be checked outside the sandbox before diagnosing driver compatibility. No driver installation or system configuration changes were needed.

Built the third-party PyTorch/DLPrimitives OpenCL backend at revision `ae2d35eb09398cb22489b5b164475c6327e48e2b` (submodule `331118d3af1892aad1b089e4964101e3269af2ce`), with source under `build/_deps/pytorch_dlprim-src` and CMake/Ninja output under `build/opencl`. Installed build-only pybind11 2.13.6 in `.venv`; `requirements-opencl.txt` records it. An initial import failed because the upstream Linux extension linked an incompatible system `libpython3.12` (`XML_SetHashSalt16Bytes` missing). Globally preferring Conda libraries also broke Torch's library resolution, so that workaround was discarded. Removed the unnecessary Linux `libpython` link, retaining its Windows conditional link. The exact small source patch is preserved in `patches/pytorch-opencl-python-link.patch` and verified with reverse `git apply --check` against the built source. `OPENCL.md` records reproducible checkout/configure/build commands and measured limitations.

Added `scripts/ex9_opencl.py` as the optional entry point. It registers `pytorch_ocl`, then calls the shared Keras exercise with `ocl:0`, writing separate `models/esc50_keras_opencl.keras`, `models/esc50_keras_opencl_metadata.json` and `reports/ex9_opencl_history.csv`. `ex9.main(device="cpu")` retains the CPU default. Models initialize on CPU and move to the requested device before compilation/training under `keras.device(device)`. Confirmed that constructing `torch.Generator(device="ocl:0")` fails because this third-party backend does not register a generator; CPU initialization avoids changing Keras initializers or the installed Keras code. Metadata now records the selected device.

Host verification: tensor arithmetic executed on `ocl:0`; the PyTorch CNN's eval logits matched the CPU reference with maximum absolute error 4.470348358154297e-08. Backpropagation produced finite gradients for all parameters and Adam updated GPU weights. Keras variables resided on `ocl:0` and `fit()` completed. A separate integration run completed two epochs over four real training clips with four real validation clips, fitting input normalization only on those training clips. Best `.keras` checkpoint reloaded on CPU with matching validation loss/accuracy and optimizer iteration count, then returned matching logits after movement back to OpenCL. Temporary training outputs were removed. All previous model/report artifacts passed before/after hash checks; test recordings were not loaded.

Keras emitted CPU-fallback warnings for `aten::var.correction`, `aten::rsqrt.out` and `aten::prod`. Execution is mixed GPU/CPU. A limited synchronized benchmark used `train_on_batch`, batch size 32 from four repeated real training clips, four CPU threads, identical initial weights, two warmup steps and five timed steps per device. Median CPU time 0.8267616829834878 s/batch; OpenCL 3.7246280340477824 s/batch, about 4.5 times slower. This does not measure a full epoch or prove that fallbacks alone explain the gap. Raw samples and provenance are in `reports/opencl_check.json`. No full-dataset GPU epoch or 20-epoch OpenCL experiment has run. Leave CPU as the default while keeping the requested OpenCL path available.

### Exercises 8 and 9 aligned — agent verified 2026-12-15

At the learner's request, aligned the two self-contained framework examples without adding shared infrastructure. Both retain the same 26,658-parameter CNN, source-disjoint manifest, log-mel settings, seed 0, batch size 32, Adam lr 0.001 and 20-epoch CPU defaults. Made BatchNorm parameters explicit: PyTorch momentum 0.1 weights new batch statistics, while Keras momentum 0.9 retains old statistics; epsilon is 1e-5 in both. Adam betas are explicitly (0.9, 0.999), epsilon 1e-8. Ex8 now initializes convolution/classifier weights with Xavier uniform (the same distribution as Keras Glorot uniform) and classifier bias with zeros. Keras initializer names are explicit; its seeded initial weights are unchanged by this edit. Ex8's initialization changes future training results relative to its previous defaults.

Ex8 now fits the same scalar training mean/variance using NumPy float64 accumulation and a variance floor of 1e-12, then applies float32 normalization. Ex9 retains its saved input-normalization layer. Native layouts remain `[batch,1,64,431]` in PyTorch and `[batch,64,431,1]` in Keras. Framework-native checkpoint formats and existing output filenames remain unchanged. Future Ex8 history files now match Keras CSVLogger exactly: columns `epoch,accuracy,loss,val_accuracy,val_loss` with zero-based epoch indices. Terminal epochs and Ex8 checkpoint epoch fields remain one-based. Previously saved artifacts were not rewritten.

Verification in `.venv/bin/python` (PyTorch 2.6.0+cpu, Keras 3.16.0 torch backend): checked shared configuration and unchanged seeded Keras initial weights; ran two epochs in each framework on five real training and five validation clips with batch size 3 to exercise partial batches. Both histories have the same columns/indices and finite metrics. Reloaded each best checkpoint and reproduced its validation metrics; checked best-epoch indexing and Keras optimizer iteration count. Normalized training and validation arrays are bit-identical after axis transposition. Transferred the trained PyTorch weights and nontrivial BatchNorm state into Keras: complete inference paths agree within 1e-6 (observed maximum absolute logit difference 5.960464477539063e-08). Existing model/report hashes are unchanged; temporary check outputs were removed and no test audio was read. No full 20-epoch experiment was rerun for alignment.

Matching configuration and initialization distributions does not imply matching sampled weights, minibatch order or complete training trajectories. BatchNorm running-variance updates and Adam numerical details also differ by framework. Keep this distinction when comparing results. The optional OpenCL runner continues to reuse Ex9; this alignment did not change its device handling or rerun GPU timing.

### Training history viewer — agent verified 2026-12-15

At the learner's request, added `scripts/plot_history.py`. It prints selected CSVs as full tables and plots training/validation cross-entropy and percentage accuracy side by side. Multiple files overlay with one color per file, solid training curves and dashed validation curves. Plot epochs are one-based; printed tables preserve the source CSV values. Supports both the aligned/Keras column names with zero-based epoch indices and the original Ex8 column names with one-based epochs. No arguments selects `reports/ex9_history.csv`; positional paths select one or more files. `--save PATH` exports a figure instead of opening a window. No dependencies were added and training scripts/data were not changed.

Verified the existing `reports/ex8_v2_history.csv` and `reports/ex9_history.csv` together headlessly, exported a temporary PNG and visually inspected readable axes, percentages, legends and curves. Also successfully rendered the original `reports/ex8_history.csv` using its legacy schema. Existing CSV files were read only. The utility has not been tested with a live GUI window in the agent environment.

Both current v2/Keras histories contain 20 epochs. CSV-reported final metrics: Ex8 v2 training accuracy 48.83%, validation accuracy 39.45%, validation loss 2.137030; Ex9 training accuracy 51.33%, validation accuracy 43.97%, validation loss 2.129594. These observations come from existing saved CSVs, not fresh agent training or checkpoint evaluation. Do not infer framework superiority from these single runs.

### Ex8 OpenCL and shared Ex9 stopping — agent verified 2026-12-15

The learner requested checking Ex8 with OpenCL as well as completing the pending Ex9/OpenCL alignment. Added `scripts/ex8_opencl.py`, reusing the direct PyTorch loop with `device="ocl:0"` and separate `models/esc50_cnn_v2_opencl.pt` / `reports/ex8_opencl_history.csv` outputs. Ex8's main now accepts device and explicit output-path arguments, moves the model and each batch to the selected device, and evaluation uses the model's device. Saved state tensors are moved to CPU for portable `weights_only=True` reloads. The default Ex8 remains CPU with 20 epochs. Its checkpoint records the training device.

Completed the previously announced Ex9 change: maximum 100 epochs, EarlyStopping on minimum `val_loss`, patience 10, restoring best weights, alongside the existing best-model checkpoint. Ex9 and its OpenCL runner use exactly the same callback/configuration path. Ex9 main accepts explicit checkpoint/metadata/history paths; the OpenCL wrapper no longer mutates Ex9's global path constants. Metadata records planned maximum epochs, patience, actual `epochs_completed` and one-based `best_epoch`. No complete 100-epoch run has been launched. Both scripts still start fresh rather than automatically resuming existing checkpoints.

Host verification used the existing OpenCL build and added no dependencies or driver changes. A test harness that imported CPU/audio modules before the OpenCL bridge hit an older Conda C++ runtime (`GLIBCXX_3.4.32` missing). Loading the bridge first, as both provided entry points do, resolved it without replacing libraries. Ex8's original and new CPU paths ran two epochs on five real training and five validation clips with batch size 3; their history DataFrames match exactly. The new OpenCL path also completed two epochs with partial batches, finite metrics and portable CPU checkpoint tensors. Reloaded its best checkpoint on CPU and reproduced validation metrics, then compared inference after movement back to OpenCL within tolerance 1e-5.

Verified Ex9's shared early-stopping path on both CPU and OpenCL using a controlled validation plateau: five real training/five validation clips, test-only learning rate 0, frozen BatchNorm, maximum five epochs and patience one. Both stopped after two epochs, selected epoch one, recorded correct metadata and reloaded the best checkpoint with the expected optimizer iteration count. Production learning rate 0.001, trainable BatchNorm, cap 100 and patience 10 were not changed by the temporary checks. Existing model/report artifacts passed before/after hashes; all training outputs from these checks were temporary. Test audio was not read.

Direct PyTorch benchmark: batch 32 from four repeated real training clips, four CPU threads, two warmup steps and five synchronized timings, including transfers, forward/backward, Adam and loss/accuracy readout. Median CPU 0.6190555170178413 s/batch; OpenCL 2.0689283789834008 s/batch, about 3.34 times slower. Raw samples and provenance are in `reports/ex8_opencl_check.json`. This is a limited batch benchmark, not full-epoch timing, and it was measured separately from the earlier Keras benchmark. No full-dataset GPU epoch or 20-epoch Ex8 OpenCL experiment has run. CPU remains the default. `OPENCL.md` documents both commands and the import-order requirement.

### Keras longer run — early stopping confirmed at epoch 54

The learner reported `Epoch 54: early stopping`. Agent inspected `reports/ex9_history.csv` and `models/esc50_keras_metadata.json`: CPU run capped at 100 epochs completed 54; patience 10; best validation loss at epoch 44 (CSV index 43), loss 1.5734987258911133 and validation accuracy 54.27%. Epochs 45-54 never improved that loss. Epoch 54 loss was 1.590459 and validation accuracy 56.78%, so the higher final accuracy did not reset the loss-based patience counter. Training loss fell from 1.314947 at epoch 44 to 1.143414 at epoch 54. Monitoring loss can disagree with monitoring accuracy because loss also depends on the predicted probabilities, including confidence in incorrect predictions. This alone does not establish that no later epoch could improve.

The configured checkpoint/restore criterion is minimum validation loss, so epoch 44 is the selected model. On the learner's subsequent performance question, the agent independently reloaded `models/esc50_keras.keras` and evaluated all 398 validation clips using the model's saved normalization. Reproduced loss 1.5734987258911133 and accuracy 0.5427135825157166: 216 correct, 182 incorrect. Epoch 54's logged 56.78% corresponds to 226/398, but that model was not selected by the loss criterion. No retraining, settings changes or test-audio evaluation occurred.

### Validation error analysis — saved Keras model

Ran the saved epoch-44 model on the 398 validation clips and counted top predictions by true class. Confirmed 216 correct. Fireworks and pouring water scored 8/8 each. Laughing and drinking/sipping scored 0/8 each. The model labeled five clapping clips as rain, five water-drop clips as mouse clicks, and five laughing clips as hen. These are counts from one validation fold with seven or eight clips per class. The next exercise is to compare a misclassified clip with an example of its predicted class and inspect their log-mel spectrograms.

### Exercise 10 — classify waveforms with Conv1D

At the learner's request, `scripts/ex10.py` trains a Keras CNN directly on waveform samples. It reuses Exercise 9's manifest, seed, batch size and Adam learning rate, and uses the same 1,200 training and 398 validation clips. It reads mono WAVs and downsamples by two with `scipy.signal.resample_poly`, giving 110,250 time samples at 22.05 kHz per input. The saved model normalizes inputs using one mean and variance fitted on the training waveforms. The first convolution learns 16 filters of 64 taps and advances by 16 samples per output. The three convolution blocks use 16, 32 and 64 filters, followed by global averaging and 50 logits. This model has 25,490 trainable parameters compared with 26,658 in Exercise 9.

Run `.venv/bin/python scripts/ex10.py` for the 20-epoch CPU pilot. The script saves the checkpoint with the lowest validation loss to `models/esc50_waveform.keras`, the class mapping and resampling settings to `models/esc50_waveform_metadata.json`, and learning curves to `reports/ex10_history.csv`.

Completed all 20 epochs on CPU. The saved epoch-20 waveform checkpoint reproduced validation loss 2.573533296585083 and accuracy 122/398 (30.65%) after reload. Peak waveform validation accuracy was 142/398 (35.68%) at epoch 19. Within the first 20 epochs of the existing log-mel run, its minimum loss and peak accuracy were at epoch 20, with loss 2.129593849182129 and accuracy 175/398 (43.97%). These results compare two CNNs at the same epoch budget on the same fold. The waveform model also changes the convolution geometry and input bandwidth, so the comparison does not isolate the effect of replacing log-mel features. No test waveforms were read.

### Exercise 11 — deeper waveform CNN

At the learner's request, `scripts/ex11.py` reuses Exercise 10's training loop with two convolutions in each of the three blocks. Each new convolution uses a three-sample kernel at unit stride on the block's feature maps, followed by batch normalization and ReLU. Pooling, channel counts, waveform preprocessing, optimizer, batch size and the 20-epoch CPU budget carry over from Exercise 10. The extra layers increase trainable parameters from 25,490 to 41,842. Run the deeper variant with `.venv/bin/python scripts/ex11.py`. It saves `models/esc50_waveform_deep.keras`, `models/esc50_waveform_deep_metadata.json` and `reports/ex11_history.csv`.

Completed all 20 epochs over 1,200 training and 398 validation clips. The selected epoch-19 checkpoint reproduced validation loss 2.3327226638793945 and accuracy 139/398 (34.92%) after reload. The highest validation accuracy was 148/398 (37.19%) at epoch 20. The three-layer waveform checkpoint scored 122/398 (30.65%) with loss 2.573533296585083. The log-mel run at the same epoch budget scored 175/398 (43.97%) with loss 2.129593849182129. This single comparison changes both depth and parameter count. Verified the saved models have three and six convolutions respectively, and checked baseline model and history hashes. Fold 5 remains held out.

### Resume here — compare the waveform models

Exercise 10 now uses `range(convolutions_per_block)` to step through the convolution layers within each block. Depth zero uses the block's configured kernel size and stride. Later layers use kernel size three and stride one, with pooling after the inner loop. Verified that depths one and two match the saved model configurations, and that depth three builds nine convolutions, three pooling layers and produces 50 logits in a forward pass. Next, predict the layer counts from the depth before inspecting `model.summary()`.

The learner trained Exercise 11 with three convolutions per block for 20 epochs. Verified nine `Conv1D` layers in the saved checkpoint configuration. The history and metadata agree that epoch 18 reached the lowest validation loss of 2.1792 and the highest accuracy of 170/398 (42.71%). At epoch 20, validation loss was 2.3176 and accuracy was 146/398 (36.68%). These values come from the learner's run and reload. The nine-layer run uses the previous Exercise 11 output paths, so the current CSV and checkpoint are for nine layers and the earlier six-layer results are recorded above. The plot is `reports/ex11_learning_curves.png`.

Run `.venv/bin/python scripts/plot_history.py reports/ex10_history.csv reports/ex11_history.csv` to compare three and nine convolutions at a fixed epoch budget. Examine the final epochs to see how validation scores change as training loss continues to fall.

Use the local interpreter directly: `.venv/bin/python scripts/ex9.py`, or activate it with `source .venv/bin/activate` and run `python scripts/ex9.py`. Select `.venv/bin/python` in VS Code. For recreating this overlay environment, use the existing Conda interpreter with `python -m venv --system-site-packages .venv`, then `.venv/bin/python -m pip install -r requirements-keras.txt`; existing project audio/PyTorch dependencies must already be available.

Explain `Sequential`, `compile`, `fit`, channels-last layout, sparse labels/from-logits loss and checkpoint/CSV callbacks one manageable step at a time as needed. Review why the 54-epoch run selected epoch 44 despite higher accuracy at epoch 54. Keep test audio held out and preserve the current checkpoint/history before another experiment. Ex9 retains its 100-epoch maximum and patience 10; Ex8 remains at 20 epochs. Do not silently change the monitoring criterion or imply early stopping proves an absolute accuracy ceiling.

Optional GPU commands: `.venv/bin/python scripts/ex8_opencl.py` or `.venv/bin/python scripts/ex9_opencl.py`, run from a fresh host-terminal process with GPU access. Both currently benchmark slower than their respective CPU paths; avoid silently changing the default or claiming GPU speedup. Any later GPU/backend optimization is a separate experiment.

### Following exercise — WAV integrity and acoustic quality

The current introductory exercise loads one WAV with SoundFile and NumPy. After the metadata checks, extend the audit to the dataset. Construct a quality DataFrame with filename, readability, sample rate, channel count, duration, finite-value check, RMS, peak, crest factor, DC offset and clipping indicator. Handle empty or unreadable files and zero RMS explicitly. Treat near-full-scale samples as a clipping proxy, not definitive evidence of clipping. Inspect unusual recordings before deciding whether to exclude or transform them. Do not automatically remove quiet or noisy signals or normalize away meaningful amplitude information. Keep a reproducible report and preserve raw files.

## Evaluation principles for later weeks
Use the official ESC-50 folds; do not randomly split correlated excerpts. Separate model selection from final evaluation (e.g. reserve a test fold and use other folds for validation, or nested cross-validation for benchmark reporting). Fit scalers and other learned transforms only on training data. Report appropriate classification metrics, confusion matrix, variability across folds and limitations. Do not report performance until experiments are actually run.

## Progress log
- Week 1: metadata loading, descriptive statistics and source distribution confirmed by learner. Next: source-level leakage and metadata integrity checks, then WAV audit.
- 2026-12-10: learner requested a fresh start and selected `scripts/ex1.py`. Preserve prior results; current next step is loading and displaying five filename/label pairs. Script execution remains unverified.
- 2026-12-10: learner supplied successful `scripts/ex1.py` output with five filename/category pairs. CSV loading/display milestone complete. Next: count clips per class using `value_counts()`; output pending.
- 2026-12-10: learner supplied all class counts: 50 classes with 40 clips each. Class-count milestone complete. Next: select dog clips with a Boolean mask and interpret the filtered table; output pending.
- 2026-12-10: learner supplied successful `scripts/ex2.py` dog-filter output: 40 matching rows, five displayed via `head()`. Next: clarify display versus table size and inspect all matching filenames.
- 2026-12-10: learner confirmed understanding of `head()` versus full table size. Next: retrieve a single filename with `.iloc[0]`, then open one WAV in a following exercise.
- 2026-12-10: filename retrieval is present in `scripts/ex2.py`; learner reported done without showing output. SoundFile import verified in the agent terminal. Next: load the selected WAV and report array shape/sample rate; audio results pending.
- 2026-12-10: learner supplied `scripts/ex3.py` output: array shape `(220500,)`, sample rate 44100 Hz. One-WAV loading milestone complete; calculated duration 5 seconds. Next: plot and describe the waveform; plot pending.
- 2026-12-11: learner reported visual event estimates: onset 2.25 s, end 2.55 s, maximum 2.35 s. Estimated duration 0.30 s; boundaries and maximum not independently measured. Next: extract this interval with NumPy slicing and report shape/duration; output pending.
- 2026-12-11: learner explicitly skipped manual cropping and requested automation. Revised next step: whole-clip RMS/peak on one WAV, then an automated table across the dataset. No extraction or feature calculation has been confirmed.
- 2026-12-11: learner supplied `scripts/ex4.py` results for the first dog WAV: duration 5.0 s, RMS 0.04152475547692333, peak 0.99884033203125. One-file measurement milestone complete. Next: automate duration/RMS/peak across all metadata rows in `scripts/ex5.py`; batch output pending.
- 2026-12-11: learner supplied `scripts/ex5.py` preview and shape `(2000, 10)`; batch measurements completed according to learner run. Agent checked two vacuum-cleaner WAVs and verified exact peaks of 1.0 arise from samples equal to -1.0. Next: clarify the learner's concern about the output before further analysis.
- 2026-12-11: learner clarified dog-only scope. Agent corrected the feature-table copy and loop in `scripts/ex5.py`, then ran it successfully: `(40, 10)`, preview contains only dog clips. Next: interpret dog-only measurements before expanding scope.
- 2026-12-11: learner supplied the corrected dog-only output `(40, 10)` and confirmed it works. Unused first-filename assignment removed in learner code. Next: summarize duration/RMS/peak for all 40 dogs with `describe()`; summary pending.
- 2026-12-11: learner supplied dog-only `describe()` results: all durations 5 s; RMS min 0.020479, median 0.091907, mean 0.109792, max 0.338713. Next: identify min/max RMS filenames with `idxmin()`/`idxmax()` and `.loc`; output pending.
- 2026-12-11: learner identified RMS extremes: index 1097 / `3-170015-A-0.wav` (RMS 0.020479, peak 0.470947), index 954 / `3-144028-A-0.wav` (RMS 0.338713, peak 1.0). Next: compare both waveforms with shared amplitude limits; plot and interpretation pending.
- 2026-12-11: learner compared the two waveforms and reported smaller amplitudes plus more quiet time in the lower-RMS clip. Comparison code verified present; visual interpretation is learner-reported. Next: check dog-only feature table for duplicate filenames and missing measurements; output pending.
- 2026-12-11: learner confirmed dog-only feature-table checks: zero duplicate filenames, zero missing duration/RMS/peak values. Next: check source/fold separation for the same dog subset; output pending.
- 2026-12-11: learner reported zero sources spanning folds in the dog subset. Dog-only source separation check complete. Next: save `data/processed/dog_features.csv` with `index=False`; export pending.
- 2026-12-11: agent verified exported `data/processed/dog_features.csv`: `(40, 10)`, only category dog. Learner requested moving on to NN preprocessing. Next: explain representation/splitting/normalization and generate one log-mel spectrogram; classifier class scope remains undecided and no training has run.
- 2026-12-11: learner agreed to proceed with deep-learning preparation. Agent created and ran `scripts/ex6.py` headlessly: first dog WAV -> float32 log-mel array `(64, 431)`, all finite. Inspected temporary plot. Next: learner runs and interprets the spectrogram; no CNN has been built or trained.
- 2026-12-11: learner identified the spectrogram's strongest region as middle frequencies, consistent with the inspected plot. PyTorch 2.6.0+cpu import verified. Next: learner converts the NumPy log-mel array to a four-dimensional CNN tensor and reports its shape; conversion and training pending.
- 2026-12-11: learner confirmed tensor shape `torch.Size([1, 1, 64, 431])`; conversion present in `scripts/ex6.py`. Next: choose classifier classes (full ESC-50 or dog/cat), then define and verify partitions before building/training the CNN.
- 2026-12-11: learner chose full ESC-50. Agent verified full metadata and discovered four cross-fold source IDs. Created/ran `scripts/ex7.py`, preserving test fold 5 and flagging two overlapping validation entries: train 1200, validation 398, test 400, all 50 classes and zero source overlap across partitions. Saved 2,000-row split manifest including two excluded records. Next: learner inspects splits, then define a 50-output CNN and perform one forward pass; no training yet.
- 2026-12-11: learner confirmed fold/exclusion roles. Agent created and verified untrained `scripts/ex8.py` forward pass (`[1, 50]`, 2,098 parameters), then learner explicitly asked to proceed step by step. Revised next exercise: one Conv2d layer on the existing tensor, predict/inspect `[1, 8, 64, 431]`; learner result pending. No further full-model implementation until layers are understood.
- 2026-12-11: learner confirmed first convolution output `torch.Size([1, 8, 64, 431])`; code verified in `scripts/ex6.py`. Next single step: apply ReLU and inspect shape/minimum; output pending. No weights have been trained.
- 2026-12-11: learner confirmed ReLU shape `[1, 8, 64, 431]` and minimum 0.0. Next single step: MaxPool2d(2), predict/inspect `[1, 8, 32, 215]`; output pending.
- 2026-12-11: learner confirmed pooling output `[1, 8, 32, 215]`; pooling code verified in `scripts/ex6.py`. Next single step: Conv2d(8, 16, 3, padding=1), inspect activation and weight shapes; output pending.
- 2026-12-11: learner confirmed second convolution activation `[1, 16, 32, 215]` and weights `[16, 8, 3, 3]`. Next: reuse ReLU, then global average pooling to one value per map; learner output pending.
- 2026-12-11: learner confirmed global average pooling output `[1, 16, 1, 1]`; code verified in `scripts/ex6.py`. Next single step: flatten to `[1, 16]`; learner output pending.
- 2026-12-11: learner confirmed flattened feature shape `[1, 16]`; code verified in `scripts/ex6.py`. Next single step: Linear(16, 50) and raw class-score shape; learner output pending.
- 2026-12-11: learner confirmed classifier output `[1, 50]`; code verified in `scripts/ex6.py`. Next proposed step is cross-entropy. Learner asked which script; clarified current step-by-step work remains in `ex6.py`, while `ex8.py` is the earlier complete draft. Loss implementation and training remain pending.
- 2026-12-11: learner requested finishing `ex6.py`. Agent added seed 0 and metadata-target cross-entropy, ran the full script successfully: target 0, loss 0.7319671511650085, prior shapes unchanged. Forward/loss exercise complete in agent run; learner interpretation pending. No backward pass or weight updates. Next: explain loss, then gradients one step at a time.
- 2026-12-11: learner requested proceeding from loss to gradients. Next single operation: learner adds `loss.backward()` in `ex6.py` and inspects classifier/first-convolution gradient shapes. Backward execution and all weight updates remain unverified/unimplemented.
- 2026-12-11: learner confirmed backward gradient shapes `[50, 16]` and `[8, 1, 3, 3]`; code verified in `ex6.py`. Next single step: SGD at lr=0.001 over all conv/conv2/classifier parameters, inspect largest classifier-weight change. No optimizer update has been run or confirmed.
- 2026-12-11: learner added SGD code and asked whether `ex6.py` uses real data. Agent ran the current script: first dog WAV, target 0, pre-update loss 0.7319671511650085, classifier-weight change 0.03242561221122742. One real-example update verified; new loss and full-dataset training pending. Explain per-run weight reinitialization before proceeding.
- 2026-12-11: learner authorized full NN training in `ex8.py`. Agent implemented and completed 20 CPU epochs over 1,200 training clips, validating on 398. Selected epoch 20 by loss: validation loss 3.396999434610108, accuracy 36/398 (9.05%). Saved checkpoint/history/curves and reproduced validation metrics after checkpoint reload. Test audio remains held out. Next: learner interprets first-run curves and reviews the training loop before another experiment.
- 2026-12-11: learner flagged poor accuracy. Agent evaluated the fixed saved checkpoint on training data: 101/1200 (8.42%), loss 3.388867422739665, versus validation 9.05% / 3.396999434610108. Both fits are poor and losses still decline. Next proposed controlled experiment: 100 epochs, keeping other settings fixed and preserving the 20-epoch baseline. No experiment changes or longer training run yet; test audio remains held out.
