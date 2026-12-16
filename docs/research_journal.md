# Hinglish Hate Speech Research Journal

## Project Direction

Working title: **Cross-Dataset Evaluation of mBERT and MuRIL for Hate Speech Detection in Hinglish Code-Mixed Text**.

Core question:

> Does Indian-language-specific pretraining in MuRIL improve Hinglish hate/offensive speech detection compared with general multilingual pretraining in mBERT, especially when models are evaluated across datasets rather than only on one split?

Current refined hypothesis:

> MuRIL may perform better on Indian-language and Devanagari-heavy material, but mBERT may remain competitive or outperform it on noisy Romanized Hinglish because much social media Hinglish uses Latin script and English-like subword patterns.

## What We Know So Far

- The current repository contains local checkpoints for mBERT and MuRIL under `Models/`.
- The local Kaggle source file has 29,550 rows before the Hinglish-only controlled subset is selected.
- A quick audit showed labels are fairly balanced: 15,825 non-hate rows and 13,725 hate rows.
- The same audit showed the dataset is not purely Hinglish:
  - `english`: 15,000 rows
  - `hindi`: 9,767 rows
  - `hinglish`: 4,783 rows
- This means the Kaggle source is useful, but the controlled research file must be the documented Hinglish subset rather than the entire raw file.
- The existing 79-row benchmark produced collapsed behavior:
  - mBERT predicted hate only once.
  - MuRIL predicted no hate at all.
  - This suggests we need better evaluation, clearer datasets, and likely better training/label handling before drawing conclusions.

## Challenges

- Dataset provenance matters: some available code-mixed datasets may reflect Pakistani or broader South Asian language use rather than Indian Hinglish.
- Twitter/X API access is no longer as simple as older Tweepy tutorials imply. Current X API access is usage-priced, and recent search is limited to recent windows unless broader access is available.
- Hate speech labels are subjective and depend on annotation guidelines.
- Keyword-based collection can bias the dataset toward obvious slurs and miss implicit hate.
- Aggressive cleaning may remove useful signals for transformer models.
- Existing public datasets use different label schemes, platforms, and definitions of hate/offensive speech.

## Current Plan

1. Improve the codebase so future experiments are reproducible.
2. Audit the Kaggle Hinglish subset and any newly added dataset with the same script.
3. Collect metadata for candidate datasets before adding them.
4. Standardize all datasets into a common processed schema:
   - `text`
   - `label`
   - `dataset`
   - optional `source`, `language`, `target_group`, `notes`
5. Run in-domain, cross-dataset, and leave-one-dataset-out experiments.
6. Use macro F1 and hate-class F1 as primary metrics, not accuracy alone.
7. Do manual error analysis for paper discussion.

## Changes Made On 2026-06-24

- Added `requirements.txt` dependencies.
- Created a local `.venv` after a global Python install produced dependency conflicts with `aider-chat`. Future runs should use `.venv/bin/python`.
- Added `scripts/audit_dataset.py` for fast CSV dataset audits without requiring pandas.
- Added `experiments/run_benchmark.py` for batched local checkpoint evaluation.
- Added `experiments/train_transformer.py` as a shared fine-tuning runner for mBERT/MuRIL, replacing the need to maintain two near-identical training scripts for future experiments.
- Added device-specific training wrappers for Mac/MPS, Colab/CUDA, and CPU/debug runs.
- Added `scripts/prepare_kaggle_hinglish_dataset.py` to standardize the Kaggle Hinglish source and split it by language.
- Added `docs/dataset_candidates.md` to track possible datasets and access concerns.
- Added `docs/experiment_plan.md` to define the experimental matrix and paper-facing methodology.
- Added this journal so future work can quickly recover context.
- Added `.gitignore` so generated environments, runs, and large model weights are not accidentally pushed to GitHub.

## Local Training Run On 2026-06-24

Environment:

- Machine: Apple M4 Max, 64 GB RAM.
- PyTorch MPS was available.
- Training used `experiments/train_mac_mps.py`.
- Dataset: `data/processed/kaggle_hinglish_hate.csv`.
- Rows: 4,780.
- Label balance: 2,914 non-hate, 1,866 hate.
- Split: 80/20 stratified, seed 42.
- Epochs: 2.
- Batch size: 8.

Saved-checkpoint benchmark before retraining:

| Model | Accuracy | Hate F1 | Hate Recall | Macro F1 | TP | FN |
|---|---:|---:|---:|---:|---:|---:|
| mBERT existing checkpoint | 0.519 | 0.050 | 0.026 | 0.364 | 1 | 38 |
| MuRIL existing checkpoint | 0.506 | 0.000 | 0.000 | 0.336 | 0 | 39 |

Hinglish-only validation after retraining:

| Model | Accuracy | Hate F1 | Hate Recall | Macro F1 |
|---|---:|---:|---:|---:|
| mBERT | 0.711 | 0.514 | 0.391 | 0.654 |
| MuRIL | 0.665 | 0.331 | 0.212 | 0.554 |

Original 79-row benchmark after Hinglish-only retraining:

| Model | Accuracy | Hate F1 | Hate Recall | Macro F1 | TP | FN |
|---|---:|---:|---:|---:|---:|---:|
| mBERT | 0.519 | 0.136 | 0.077 | 0.402 | 3 | 36 |
| MuRIL | 0.646 | 0.500 | 0.359 | 0.613 | 14 | 25 |

Interpretation:

- The existing saved checkpoints at the start of this session had collapsed toward predicting non-hate.
- Retraining on the Hinglish-only subset restores hate detection.
- mBERT performs better on the held-out split from the Kaggle Hinglish Hate subset.
- MuRIL performs better on the small handmade benchmark.
- The 79-row benchmark appears definitionally noisy: many positive labels are generic negative statements rather than strict targeted hate, while both models still miss several clearly targeted/religious examples.
- This supports the broader research direction: results depend heavily on dataset definition, domain, label policy, and evaluation set.
- Transformers 4.57.6 emits a `fix_mistral_regex` warning when loading the saved BERT/MuRIL tokenizers. Trying that flag crashes BERT tokenizers, so the code intentionally does not use it.

## Near-Term TODO

- Run the audit script on each processed dataset whenever the Python environment is ready.
- Move legacy benchmark outputs into `results/` after confirming nothing depends on the old location.
- Download or request access to candidate datasets.
- Create conversion scripts for each dataset once files are available locally.
- Build a single training script that accepts `--model`, `--train-csv`, and `--test-csv`.
- Add a paper outline in `paper/outline.md` once the dataset set is finalized.

## Changes Added After Initial Training

- Added `docs/evaluation_explanation.md` to explain benchmark, validation, accuracy, precision, recall, F1, and confusion matrix terminology.
- Added `experiments/run_baselines.py` for TF-IDF + Logistic Regression and TF-IDF + Linear SVM baselines.
- Added `scripts/make_results_summary.py` to generate `results/summary.md` with clean paper-facing tables.
- Added `paper_outline.md` in the project root.
- Added `docs/project_chronology.md` to preserve the full sequence from the existing project state at the start of this session through current experiments.
- Updated experiment scripts so benchmark/baseline/summary results print clean terminal tables and save labeled CSV/Markdown files.
- Deleted duplicate default benchmark outputs: `results/benchmark_summary.csv` and `results/benchmark_results_detailed.csv`.
- Added `data/README.md` to document raw/processed data handling and GitHub safety.
- Cloned and inspected `cm-hate-speech-detection` under `data/raw/`.
- Added `scripts/convert_cm_hate_speech.py` and converted the usable text-bearing files into project schema.
- Cloned and inspected THAR under `data/raw/THAR`; it contains `THAR-Dataset.csv`.
- Added `scripts/convert_thar.py` for the THAR targeted religious hate dataset.
- Added `docs/dataset_registry.md` and `docs/result_reporting_protocol.md` so future paper sections label dataset situation and citation/caveats clearly.
- Added `docs/model_registry.md` to explain current checkpoint folders and define dataset-aware names for future trained models.
- Added `docs/dataset_acquisition_log.md` to separate usable datasets from blocked/contact-only/context-only sources.

## External Dataset Notes On 2026-06-24

First inspected dataset:

- `cm-hate-speech-detection`
- Indian politics / Hindi-English code-mixed context.
- Usable converted code-mixed file: `data/processed/cm_splits_codemixed.csv`.
- Rows: 3,900.
- Label distribution: 2,455 label `0`, 1,445 label `1`.
- Important caveat: label is mapped from `offense`, so this should be described as offensive/hate-adjacent until source definitions are reviewed.
- License was not obvious in the repository; review required before publishing derived data.

Second inspected dataset:

- `THAR`
- Targeted religious hate / Hindi-English code-mixed YouTube comments.
- Usable converted file: `data/processed/thar_religion.csv`.
- Rows: 11,549.
- Label distribution: 6,095 label `0`, 5,454 label `1`.
- Important caveat: this is narrow targeted religious hate, not general Hinglish hate speech.

## Cross-Dataset Baseline Run On 2026-06-24

Added and ran `experiments/run_cross_dataset_baselines.py`.

Setup:

- Models: TF-IDF + Logistic Regression and TF-IDF + Linear SVM.
- Usable datasets:
  - `kaggle_hinglish_hate`
  - `cm_splits_codemixed`
  - `thar_religion`
- Extra sanity evaluation:
  - `existing_79_row_benchmark`
- Deduplication: enabled by default. This removes duplicate text rows before splitting/training, mainly affecting `cm_splits_codemixed`.
- Split policy:
  - `kaggle_hinglish_hate`: stratified 80/20 split, seed 42.
  - `thar_religion`: stratified 80/20 split, seed 42.
  - `cm_splits_codemixed`: source-provided train/val/test split; train+val used for training, test used for evaluation.

Saved outputs:

- Summary metrics: `results/cross_dataset_baseline_summary.csv`
- Detailed predictions: `results/cross_dataset_baseline_predictions.csv`
- Paper-facing summary: `results/summary.md`
- Research-style report: `docs/baseline_experiment_report.md`

Key results by positive-class F1:

| Train dataset | Test dataset | Best baseline | Positive F1 | Macro F1 |
|---|---|---|---:|---:|
| `kaggle_hinglish_hate` | `kaggle_hinglish_hate` | Logistic Regression | 53.8% | 61.4% |
| `cm_splits_codemixed` | `cm_splits_codemixed` | Logistic Regression | 71.8% | 77.6% |
| `thar_religion` | `thar_religion` | Logistic Regression | 69.3% | 70.6% |
| `kaggle_hinglish_hate` | `cm_splits_codemixed` | Logistic Regression | 43.9% | 35.5% |
| `kaggle_hinglish_hate` | `thar_religion` | Linear SVM | 54.1% | 48.9% |
| `cm_splits_codemixed` | `kaggle_hinglish_hate` | Logistic Regression | 47.3% | 42.5% |
| `cm_splits_codemixed` | `thar_religion` | Logistic Regression | 59.7% | 52.3% |
| `thar_religion` | `kaggle_hinglish_hate` | Linear SVM | 34.2% | 50.8% |
| `thar_religion` | `cm_splits_codemixed` | Logistic Regression | 43.8% | 60.9% |

Interpretation:

- In-domain baselines are strong, especially on `cm_splits_codemixed` and `thar_religion`.
- Cross-dataset performance drops sharply in several directions, confirming that dataset situation and label definition matter.
- Training on `thar_religion` transfers poorly to the 79-row benchmark: both baselines catch only 2 of 39 positive benchmark examples. This is a useful sign that narrow targeted religious hate data does not automatically generalize to the benchmark's mixed/noisy positive labels.
- Training on `cm_splits_codemixed` gives the strongest baseline result on the 79-row benchmark, but that should be interpreted carefully because `cm_splits_codemixed` uses an offensive/hate-adjacent label, not strict hate.

## Transformer Cross-Dataset Evaluation On 2026-06-24

Added and ran `experiments/run_transformer_cross_dataset_eval.py`.

Setup:

- Evaluated existing session-trained transformer checkpoints:
  - `Models/mbert__train-kaggle_hinglish_hate__seed42__e2`
  - `Models/muril__train-kaggle_hinglish_hate__seed42__e2`
- Training dataset for both checkpoints: `kaggle_hinglish_hate`
- Evaluation datasets:
  - `kaggle_hinglish_hate`
  - `cm_splits_codemixed`
  - `thar_religion`
  - `existing_79_row_benchmark`
- Device: Apple MPS.
- Cleaning: minimal.
- Deduplication: enabled.

Saved outputs:

- Summary metrics: `results/transformer_cross_dataset_summary.csv`
- Detailed predictions: `results/transformer_cross_dataset_predictions.csv`
- Research-style report: `docs/transformer_cross_dataset_eval_report.md`
- Combined result summary: `results/summary.md`

Key results:

| Model | Train dataset | Test dataset | Positive F1 | Macro F1 | Positive recall |
|---|---|---|---:|---:|---:|
| mBERT | `kaggle_hinglish_hate` | `kaggle_hinglish_hate` | 51.3% | 65.6% | 38.6% |
| mBERT | `kaggle_hinglish_hate` | `cm_splits_codemixed` | 27.5% | 51.4% | 19.7% |
| mBERT | `kaggle_hinglish_hate` | `thar_religion` | 24.0% | 44.8% | 15.9% |
| mBERT | `kaggle_hinglish_hate` | `existing_79_row_benchmark` | 13.6% | 40.2% | 7.7% |
| MuRIL | `kaggle_hinglish_hate` | `kaggle_hinglish_hate` | 34.8% | 56.6% | 22.3% |
| MuRIL | `kaggle_hinglish_hate` | `cm_splits_codemixed` | 22.8% | 50.4% | 14.3% |
| MuRIL | `kaggle_hinglish_hate` | `thar_religion` | 14.2% | 41.0% | 8.2% |
| MuRIL | `kaggle_hinglish_hate` | `existing_79_row_benchmark` | 50.0% | 61.3% | 35.9% |

Interpretation:

- Kaggle-Hinglish-Hate-trained transformers are conservative on external positive labels.
- mBERT remains stronger on the held-out `kaggle_hinglish_hate` condition.
- MuRIL remains stronger on the 79-row sanity benchmark.
- Neither Kaggle-Hinglish-Hate-trained transformer transfers strongly to `cm_splits_codemixed` or `thar_religion`.
- The next model training should use `cm_splits_codemixed` and `thar_religion` directly, then evaluate with the same cross-dataset script.

## Paper Figure Generation On 2026-06-25

Added and ran `scripts/make_figures.py`.

Purpose:

- Generate reproducible paper-facing figures directly from saved results.
- Avoid manually editing charts, so figures remain consistent with CSV outputs.
- Save both PNG files for quick viewing and SVG files for paper-quality vector graphics.

Generated figures under `results/figures/`:

| Figure | Purpose |
|---|---|
| `dataset_size_label_balance` | Shows dataset size and label balance for `kaggle_hinglish_hate`, `cm_splits_codemixed`, and `thar_religion`. |
| `baseline_cross_dataset_macro_f1` | Heatmap showing best TF-IDF macro F1 across train/test dataset pairs. |
| `transformer_cross_dataset_macro_f1` | Heatmap showing best transformer macro F1 across train/test dataset pairs. |
| `transformer_cross_dataset_positive_recall` | Heatmap showing best transformer positive recall across train/test dataset pairs. |
| `best_transformer_condition_by_test_dataset` | Bar chart showing the best transformer training condition for each test dataset. |
| `kaggle_hinglish_hate_baseline_vs_transformer` | Bar chart comparing best TF-IDF vs best transformer when trained on `kaggle_hinglish_hate`. |
| `transformer_positive_recall_kaggle_hinglish_hate` | Bar chart showing mBERT vs MuRIL positive recall after Kaggle-Hinglish-Hate training. |

Initial paper use:

- Dataset section: dataset size/label balance.
- Results section: baseline heatmap and transformer heatmap.
- Discussion/limitations: baseline-vs-transformer and positive-recall comparison.

## CM Transformer Training And Evaluation On 2026-06-25

Trained paired transformer checkpoints on `cm_splits_codemixed`.

New checkpoints:

- `Models/mbert__train-cm_splits_codemixed__seed42__e2`
- `Models/muril__train-cm_splits_codemixed__seed42__e2`

Training-script matched test results:

| Model | Train dataset | Test split | Accuracy | Positive F1 | Macro F1 | Positive recall |
|---|---|---|---:|---:|---:|---:|
| mBERT | `cm_splits_codemixed` | source `test`, 424 rows | 80.9% | 72.0% | 78.7% | 69.3% |
| MuRIL | `cm_splits_codemixed` | source `test`, 424 rows | 79.2% | 65.6% | 75.4% | 56.0% |

Cross-dataset evaluation was rerun with four controlled checkpoints:

- Kaggle-Hinglish-Hate-trained mBERT
- Kaggle-Hinglish-Hate-trained MuRIL
- CM-trained mBERT
- CM-trained MuRIL

Key cross-dataset observations:

- Matched CM test: mBERT is stronger than MuRIL, with 78.3% macro F1 vs 74.8%.
- CM to THAR: MuRIL is stronger than mBERT, with 59.7% macro F1 vs 58.3% and 59.5% positive recall vs 44.6%.
- CM to Kaggle Hinglish Hate: both models perform only moderately, but MuRIL is slightly stronger by macro F1.
- CM to 79-row benchmark: both models catch only 1 of 39 positive examples, reinforcing that the benchmark is not aligned with this training condition.

Updated outputs:

- `results/transformer_cross_dataset_summary.csv`
- `results/transformer_cross_dataset_predictions.csv`
- `results/summary.md`
- `results/figures/transformer_cross_dataset_macro_f1.png`
- `results/figures/transformer_cross_dataset_positive_recall.png`
- `docs/cm_transformer_training_report.md`

Interpretation:

The result no longer supports a simple one-model-wins framing. The emerging research argument is that mBERT vs MuRIL depends heavily on dataset situation and label definition. mBERT looks stronger on matched CM offensive/code-mixed evaluation, while MuRIL looks more promising for transfer from CM to targeted religious hate.

## THAR Transformer Training And Evaluation On 2026-06-25

Trained paired transformer checkpoints on `thar_religion`.

New checkpoints:

- `Models/mbert__train-thar_religion__seed42__e2`
- `Models/muril__train-thar_religion__seed42__e2`

Training-script matched test results:

| Model | Train dataset | Test split | Accuracy | Positive F1 | Macro F1 | Positive recall |
|---|---|---|---:|---:|---:|---:|
| mBERT | `thar_religion` | stratified 20%, 2,310 rows | 74.8% | 74.5% | 74.8% | 77.7% |
| MuRIL | `thar_religion` | stratified 20%, 2,310 rows | 77.9% | 77.4% | 77.9% | 80.3% |

The full transformer cross-dataset matrix was rerun with six controlled checkpoints:

- Kaggle-Hinglish-Hate-trained mBERT and MuRIL
- CM-trained mBERT and MuRIL
- THAR-trained mBERT and MuRIL

Key cross-dataset observations:

- Matched THAR test: MuRIL is stronger than mBERT, with 77.9% macro F1 vs 74.8%.
- THAR to CM: MuRIL transfers better than mBERT, with 65.1% macro F1 vs 59.8% and 53.1% positive recall vs 40.1%.
- THAR to Kaggle Hinglish Hate: both models transfer weakly; MuRIL is slightly stronger by macro F1, but both are below 47%.
- THAR to 79-row benchmark: both models catch only 2 of 39 positive examples, showing that narrow targeted religious hate training does not align with the benchmark's mixed/noisy positive labels.

Updated outputs:

- `results/transformer_cross_dataset_summary.csv`
- `results/transformer_cross_dataset_predictions.csv`
- `results/summary.md`
- `results/figures/transformer_cross_dataset_macro_f1.png`
- `results/figures/transformer_cross_dataset_positive_recall.png`
- `results/figures/best_transformer_condition_by_test_dataset.png`
- `docs/thar_transformer_training_report.md`

Interpretation:

THAR training gives the clearest MuRIL win so far, but only within the THAR dataset situation and in transfer to the CM offensive/code-mixed test. It does not make MuRIL a universal Hinglish hate detector. The stronger paper framing is now: model rankings are conditional on dataset situation, script/domain, label definition, and transfer direction.

## Primary Result Analysis On 2026-06-25

Added and ran `scripts/analyze_results.py`.

Purpose:

- Separate primary source-backed datasets from the 79-row diagnostic probe.
- Analyze matched results, cross-dataset transfer, mBERT-vs-MuRIL gaps, and transformer-vs-TF-IDF gaps.
- Produce paper-facing tables and figures without using the 79-row probe as primary evidence.

Primary datasets:

- `kaggle_hinglish_hate`
- `cm_splits_codemixed`
- `thar_religion`

Diagnostic-only dataset:

- `existing_79_row_benchmark`

Saved outputs:

- `docs/result_analysis_report.md`
- `results/result_analysis/primary_matched_transformer_results.csv`
- `results/result_analysis/mbert_vs_muril_pairwise_gaps.csv`
- `results/result_analysis/best_transformer_by_primary_test_dataset.csv`
- `results/result_analysis/transformer_generalization_gaps.csv`
- `results/result_analysis/best_transformer_vs_best_tfidf.csv`
- `results/result_analysis/diagnostic_79_row_probe_results.csv`
- `results/result_analysis/transformer_primary_macro_f1_matrix.png`
- `results/result_analysis/transformer_generalization_gaps.png`
- `results/result_analysis/transformer_vs_tfidf_delta.png`

Primary matched transformer conclusions:

| Test dataset | Best transformer | Train dataset | Macro F1 | Positive F1 | Positive recall |
|---|---|---|---:|---:|---:|
| `kaggle_hinglish_hate` | mBERT | `kaggle_hinglish_hate` | 65.6% | 51.3% | 38.6% |
| `cm_splits_codemixed` | mBERT | `cm_splits_codemixed` | 78.3% | 71.4% | 68.7% |
| `thar_religion` | MuRIL | `thar_religion` | 77.9% | 77.4% | 80.3% |

Main interpretation:

- The 79-row probe should be excluded from primary paper conclusions because it may be synthetic/manual and has uncertain provenance.
- Every primary test dataset is best served by an in-domain trained transformer, so cross-dataset transfer remains weak.
- mBERT is stronger on matched Latin-script Kaggle and CM conditions.
- MuRIL is stronger on THAR and on several THAR/CM transfer directions.
- TF-IDF baselines remain competitive; in two transfer directions, the best TF-IDF baseline beats the best transformer by macro F1.
- The paper should frame the finding as conditional model behavior across dataset situations, not a universal mBERT or MuRIL victory.

## Transformer Error Analysis On 2026-06-26

Added and ran `scripts/analyze_errors.py`.

Purpose:

- Pair mBERT and MuRIL predictions on the same primary dataset examples.
- Exclude the 79-row diagnostic probe from primary error analysis.
- Measure false negatives, false positives, model disagreements, hard false negatives, and heuristic feature-level error signals.
- Save a manual annotation template for later qualitative coding.

Saved outputs:

- `docs/error_analysis_report.md`
- `results/error_analysis/paired_transformer_predictions_primary.csv`
- `results/error_analysis/error_rate_summary.csv`
- `results/error_analysis/error_outcome_summary.csv`
- `results/error_analysis/feature_error_summary.csv`
- `results/error_analysis/error_samples.csv`
- `results/error_analysis/hard_false_negative_samples.csv`
- `results/error_analysis/top_error_terms.csv`
- `results/error_analysis/manual_error_annotation_template.csv`
- `results/error_analysis/false_negative_rates.png`
- `results/error_analysis/model_disagreement_advantage.png`

Key error-analysis findings:

- Kaggle-trained mBERT misses 84.1% of THAR positives; Kaggle-trained MuRIL misses 91.8% of THAR positives. This confirms severe under-transfer from broad Hinglish hate to targeted religious hate.
- THAR-trained models still miss many Kaggle positives: 79.4% false-negative rate for mBERT and 76.7% for MuRIL.
- On matched Kaggle, mBERT has lower false-negative rate than MuRIL: 61.4% vs 77.7%.
- On matched CM, mBERT also has lower false-negative rate than MuRIL: 31.3% vs 44.9%.
- On matched THAR, MuRIL has lower false-negative rate than mBERT: 19.7% vs 22.3%.
- On THAR-to-CM transfer, MuRIL has lower false-negative rate than mBERT: 46.9% vs 59.9%, though its false-positive rate is slightly higher.

Interpretation:

The error analysis supports the main paper story: mBERT is better at catching positives in matched Latin-script Kaggle/CM settings, while MuRIL becomes more useful for THAR and THAR-to-CM religious/offensive transfer. The remaining work is manual qualitative coding of sampled errors to explain whether failures come from label ambiguity, target-group cues, political context, transliteration, script, generic profanity, or missing context.

## Project Defense And Dataset Taxonomy Notes On 2026-06-26

Added two paper-support documents:

- `docs/project_defense_notes.md`
- `docs/dataset_taxonomy.md`

Purpose:

- make the project explainable in plain language for learning, viva-style questions, and future paper writing;
- separate model results from dataset situation so the paper does not accidentally treat all positive labels as equivalent;
- record why THAR is useful as methodological inspiration, not only as another dataset;
- preserve the correct terminology for the initial saved project checkpoints and the 79-row diagnostic probe.

Important paper-facing reminder:

- call the starting checkpoint folders "initial saved project checkpoints" rather than "old models";
- treat the 79-row file as a diagnostic probe, not a primary dataset;
- describe each result as a train-dataset/test-dataset situation with a specific positive-label meaning.

## Manual Error Coding First Pass On 2026-06-27

Added and ran `scripts/first_pass_manual_error_coding.py`.

Saved outputs:

- `results/error_analysis/manual_error_annotation_first_pass.csv`
- `results/error_analysis/manual_error_annotation_summary.csv`
- `docs/manual_error_analysis_report.md`

Purpose:

- create a first-pass qualitative coding of sampled transformer errors;
- keep the original blank annotation template unchanged;
- identify recurring reasons behind errors for paper discussion;
- provide a step-by-step guide so the annotations can be manually reviewed later.

Important caveat:

This is a first-pass structured coding aid, not final human-ground-truth annotation. The next human step is to read and revise rows in `manual_error_annotation_first_pass.csv`, especially examples marked as label ambiguity, short/contextless text, or cross-dataset label mismatch.

## Saved Model Reload Check On 2026-06-29

Reran saved-model test scripts to verify that local checkpoints still load and reproduce stored results.

Scripts/checks:

- Listed registered harness models with `experiments/run_model_harness.py --list-models`.
- Ran `experiments/run_model_harness.py --model-key all` on `benchmark_test.csv`.
- Ran `experiments/run_transformer_cross_dataset_eval.py` over all six controlled checkpoints.
- Ran legacy `experiments/run_benchmark.py` on the initial saved project checkpoints.

Saved outputs:

- `docs/model_reload_check_2026-06-29.md`
- `results/model_reload_check_benchmark_summary_2026-06-29.csv`
- `results/model_reload_check_benchmark_predictions_2026-06-29.csv`
- `results/model_reload_check_transformer_summary_2026-06-29.csv`
- `results/model_reload_check_transformer_predictions_2026-06-29.csv`
- `results/model_reload_check_initial_saved_benchmark_summary_2026-06-29.csv`
- `results/model_reload_check_initial_saved_benchmark_detailed_2026-06-29.csv`

Result:

- The six controlled saved checkpoints reproduce `results/transformer_cross_dataset_summary.csv` exactly across 24 model/train/test rows.
- Maximum difference across accuracy, precision, recall, F1, and confusion-matrix metrics was 0.
- The initial saved project checkpoints still reproduce the diagnostic-probe behavior: mBERT catches 1 of 39 positives; MuRIL catches 0 of 39 positives.

Observed warning:

- Transformers emitted the known `fix_mistral_regex=True` tokenizer warning while loading BERT/MuRIL checkpoints.
- Earlier testing showed this flag breaks these BERT-style tokenizers in this environment, so the project intentionally does not use it.

## Indo-HateSpeech Candidate Review On 2026-06-30

Reviewed Indo-HateSpeech as a possible additional dataset before mixed training.

Source:

- Mendeley Data: https://data.mendeley.com/datasets/snc7mxpj6t
- DOI: `10.17632/snc7mxpj6t.1`
- License listed by Mendeley: CC BY 4.0
- Contributor listed by Mendeley: Pravin Kaware

Downloaded files:

- `data/raw/Indo-HateSpeech/Indo-HateSpeech_Dataset.xlsx`
- `data/raw/Indo-HateSpeech/Readme.pdf`

Findings:

- Rows: 77,926.
- Labels:
  - `HS0` = No Hateful
  - `HS1` = Hateful
  - `HSN` = Extreme Hateful
- Raw label counts:
  - `HS0`: 64,194
  - `HS1`: 11,034
  - `HSN`: 2,698
- Missing comments: 1,360.
- All rows appear to come from Instagram comments across 31 post IDs.
- Median word count is 4, so many examples are very short/context-poor.
- Duplicate normalized comment rows: 20,288.
- Some sampled labels appear ambiguous, including examples marked `HS0` that still contain religiously charged or abusive language.

Decision:

- Do not add Indo-HateSpeech to the main experiment set before mixed training.
- Treat it as an accessible but noisy candidate for later secondary robustness work.
- Proceed with mixed training using the three already-audited primary datasets: `kaggle_hinglish_hate`, `cm_splits_codemixed`, and `thar_religion`.

## LaTeX Paper Draft Started On 2026-07-01

Created the first LaTeX version of the paper under `paper/`.

Files:

- `paper/main.tex`
- `paper/references.bib`

Draft framing:

- The paper is now framed around cross-dataset robustness rather than a single universal mBERT-vs-MuRIL winner.
- The central working claim is conditional: mBERT is stronger on matched Latin-script Hinglish/code-mixed offensive settings, while MuRIL is stronger on THAR targeted religious hate and some THAR-related transfer settings.
- The draft includes the primary matched results, selected cross-dataset transfer results, TF-IDF baseline comparison, false-negative analysis, limitations, and future mixed-training plan.
- The 79-row benchmark is explicitly excluded from primary conclusions because its provenance is uncertain.

Verification note:

- A PDF could not be compiled locally because no TeX compiler was available on PATH (`latexmk`, `pdflatex`, `tectonic`, `xelatex`, `lualatex`, and `bibtex` were not installed).
- The source is ready to compile in Overleaf or on a machine with a TeX distribution.

## Overleaf Self-Contained Draft Added On 2026-07-01

Created `paper/overleaf_self_contained.tex` after the first LaTeX draft did not work when pasted directly into Overleaf.

Reason:

- `paper/main.tex` depends on repository-local images and a separate `paper/references.bib` file.
- Directly pasting only `main.tex` into Overleaf can fail because Overleaf does not have those external files.

Fix:

- `paper/overleaf_self_contained.tex` embeds the bibliography using `filecontents`.
- It removes external image dependencies.
- It is intended as the easiest copy-paste version for Overleaf.

## Local PDF Paper Draft Generated On 2026-07-01

Created a local PDF paper draft after deciding not to rely on Overleaf.

Files:

- Source generator: `paper/build_paper_pdf.py`
- Output PDF: `output/pdf/hinglish_mbert_muril_research_paper_draft.pdf`

Content included:

- Research motivation and conditional claim.
- Dataset situation section covering Kaggle Hinglish, CM code-mixed offensive data, and THAR religion hate.
- Dataset graphs for size/label balance, script composition, and text length.
- Model and experimental setup for mBERT, MuRIL, and TF-IDF baselines.
- Matched transformer results.
- Cross-dataset transfer results.
- Transformer-vs-baseline analysis.
- False-negative and model-disagreement error analysis.
- Manual error coding summary.
- Main inferences, limitations, next experimental step, and references.

Verification:

- Generated successfully with ReportLab using the bundled runtime.
- Rendered with Poppler to inspect page images.
- Final PDF has 10 pages.
- Text extraction check confirmed the major sections are present.

## Research Rigor Feedback Incorporated On 2026-07-01

Added a formal roadmap after external feedback pointed out that the current draft is promising but still needs stronger research rigor.

Files added/updated:

- `docs/research_rigor_roadmap.md`
- `docs/project_map.md`
- `docs/project_defense_notes.md`
- `docs/github_release_notes.md`
- `README.md`
- `paper/build_paper_pdf.py`

Changes:

- Added a clear list of weaknesses before final paper claims:
  - one seed only;
  - no mean/std table yet;
  - no confidence intervals yet;
  - citation/license verification still pending for CM and THAR;
  - manual error examples need to be expanded;
  - mixed-dataset training still pending.
- Added a commit-and-push policy for future significant updates.
- Added a student-facing defense section explaining what should be understood and defended.
- Updated the PDF paper title line from "Research draft generated locally" to "Working Draft v0.1 - July 1, 2026".
- Added related work, a reproducibility box, and an AI-use statement to the PDF builder.

## Mixed-Dataset Experiment Plan Added On 2026-07-01

Decided that mixed-dataset training should come before broad hyperparameter sweeps.

Reason:

- Mixed training directly tests the central robustness question.
- Hyperparameter sweeps would multiply the grid before the next research direction is clear.
- Multi-seed and confidence intervals remain required later, but mixed training gives the next major result family.

Added:

- `scripts/build_mixed_training_sets.py`
- `docs/mixed_dataset_experiment_plan.md`

Important design decision:

- Mixed training sets must avoid train/test leakage.
- Kaggle and THAR use only their stratified training portions under seed 42.
- CM uses source `train` + `val`, leaving source `test` for evaluation.

## Local Training Artifact Cleanup On 2026-07-01

Paused mixed training after checking local disk usage.

Finding:

- Project folder before cleanup: about 38 GB.
- `runs/`: about 30 GB.
- `Models/`: about 6.9 GB.
- The large files in `runs/` were Hugging Face Trainer checkpoint artifacts, especially `optimizer.pt`.

Action:

- Deleted local `runs/`.
- Project folder after cleanup: about 8.4 GB.
- Free disk increased from about 120 GiB to about 153 GiB.

Trainer change:

- Updated `experiments/train_transformer.py` to use:
  - `save_total_limit=1`;
  - `save_only_model=True`;
  - `save_safetensors=True`.

Reason:

- Future training should keep only the minimum checkpoint needed during training and avoid saving huge optimizer states.
- Final usable checkpoints are still saved under `Models/`.

## First Mixed-Dataset Training Result On 2026-07-01

Completed the first mixed-dataset transformer condition: `mixed_kaggle_plus_cm`.

Files:

- Training set summary: `results/mixed_training_set_summary.csv`
- Result summary: `results/mixed_kaggle_plus_cm_transformer_summary.csv`
- Detailed local predictions: `results/mixed_kaggle_plus_cm_transformer_predictions.csv`
- Report: `docs/mixed_kaggle_cm_training_report.md`

Checkpoints trained:

- `Models/mbert__train-mixed_kaggle_plus_cm__seed42__e2`
- `Models/muril__train-mixed_kaggle_plus_cm__seed42__e2`

Key findings:

- mBERT trained on Kaggle+CM improved on Kaggle compared with Kaggle-only mBERT: Macro F1 rose from 65.6% to 68.5%, positive F1 rose from 51.3% to 56.6%, and positive recall rose from 38.6% to 45.3%.
- mBERT trained on Kaggle+CM was weaker on CM than CM-only mBERT: Macro F1 dropped from 78.3% to 71.5%.
- mBERT trained on Kaggle+CM still transferred poorly to THAR: Macro F1 49.3%, positive recall 22.9%.
- MuRIL trained on Kaggle+CM collapsed to all-negative predictions on Kaggle, CM, and THAR: zero true positives and zero false positives in all three primary evaluations.

Interpretation:

- Mixed data did not automatically create cross-dataset robustness.
- Kaggle+CM helped mBERT identify more Kaggle positives, but diluted CM-specific performance.
- The MuRIL collapse is a condition-specific failure under this seed/epoch/training mix, not a general statement that MuRIL is bad.
- THAR remains meaningfully different because its positive label is targeted religious hate rather than general hate/offense.

## MuRIL Collapse Diagnostic On 2026-07-02

Investigated why `Models/muril__train-mixed_kaggle_plus_cm__seed42__e2` predicted every primary evaluation row as negative.

Added:

- `scripts/diagnose_transformer_collapse.py`
- `docs/muril_collapse_diagnostic_report.md`
- `results/collapse_diagnostics/muril_mixed_kaggle_cm__summary.csv`

Local-only diagnostic files:

- full per-row probability CSVs;
- highest-probability and false-negative example CSVs.

Key finding:

- The model is not assigning positive probabilities near zero.
- Instead, positive probabilities are compressed into a narrow range below 0.50.
- Across evaluation sets, the maximum positive probability is about 0.466, so the default 0.50 threshold produces all-negative predictions.
- True positives have slightly higher average positive probability than true negatives, meaning the model has some weak signal.
- Lowering the threshold raises Macro F1 substantially, for example Kaggle improves from 37.9% at the default threshold to 61.2% at threshold 0.40.

Interpretation:

- This looks more like calibration/decision-boundary collapse than complete feature-learning failure.
- The next controlled check is to tune the threshold on validation data only, then apply that fixed threshold to held-out datasets.
- The final paper should not call this simply "MuRIL failed"; it should say that under the Kaggle+CM mixed condition, MuRIL learned a weak positive-class signal that remained below the standard classification threshold.

## Calibration Panel Across Checkpoints On 2026-07-02

Ran the probability-threshold diagnostic across six checkpoints:

- initial saved mBERT;
- initial saved MuRIL;
- Kaggle-only mBERT;
- Kaggle-only MuRIL;
- mixed Kaggle+CM mBERT;
- mixed Kaggle+CM MuRIL.

Files:

- Script: `scripts/diagnose_transformer_collapse.py`
- Combined result: `results/collapse_diagnostics/calibration_panel_summary.csv`
- Report: `docs/calibration_threshold_panel_report.md`

Finding:

- The earlier user memory was correct: several checkpoints are hesitant to call examples hate/offensive at the default `0.50` threshold.
- Initial saved mBERT and MuRIL both improve under lower diagnostic thresholds on Kaggle/THAR.
- Kaggle-only mBERT and MuRIL also show better positive recall when thresholds are lowered.
- Mixed Kaggle+CM MuRIL is the strongest collapse case because it predicts zero positives at `0.50`, but lower diagnostic thresholds recover substantial Macro F1 and positive recall.

Important caveat:

- These are diagnostic thresholds selected on the evaluation sets themselves.
- They are not paper-safe final results yet.
- The next fair experiment is threshold transfer: choose thresholds on validation data only, then apply those fixed thresholds to held-out test datasets.

## Validation-Selected Threshold Transfer On 2026-07-02

Ran the first fairer threshold experiment using validation-selected thresholds.

Files:

- Script: `scripts/run_threshold_transfer.py`
- Result: `results/collapse_diagnostics/threshold_transfer_summary.csv`
- Report: `docs/threshold_transfer_report.md`

Method:

- For each controlled checkpoint with an internal validation probability file, choose the threshold that maximizes validation Macro F1.
- Apply that fixed threshold to Kaggle, CM, and THAR evaluation probability files.
- Compare default threshold `0.50` against the validation-selected threshold.

Important caveat:

- For Kaggle-only checkpoints, the reconstructed internal validation split is the same split used as the Kaggle held-out evaluation in earlier experiments, so the matched Kaggle threshold rows are diagnostic rather than paper-safe.
- The CM and THAR transfer rows for Kaggle-only checkpoints remain independent.
- The mixed Kaggle+CM rows are cleaner because the internal mixed validation split is separate from the held-out Kaggle, CM, and THAR source evaluations.

Key results:

- Mixed Kaggle+CM mBERT selected threshold `0.41` and improved Macro F1 on all three held-out datasets:
  - Kaggle: 68.5% to 70.5%;
  - CM: 71.5% to 74.4%;
  - THAR: 49.3% to 53.8%.
- Mixed Kaggle+CM MuRIL selected threshold `0.42` and recovered from all-negative predictions:
  - Kaggle Macro F1: 37.9% to 60.9%, positive recall 0.0% to 52.3%;
  - CM Macro F1: 39.2% to 58.4%, positive recall 0.0% to 47.6%;
  - THAR Macro F1: 34.5% to 52.0%, positive recall 0.0% to 29.4%.
- Kaggle-only MuRIL showed a warning case: threshold transfer improved THAR but hurt CM Macro F1, because the validation-selected threshold over-predicted positives on CM.

Interpretation:

- The threshold-transfer result supports the calibration explanation: some models had useful positive-class signal that was hidden by the default `0.50` threshold.
- Calibration is not a universal fix. It can improve recall while damaging Macro F1 when the validation distribution does not match the target dataset.
- The final paper should treat threshold tuning as an analysis of model conservativeness, not as a replacement for default-threshold model comparison.

## Mixed CM+THAR Training On 2026-07-02

Ran the second mixed-dataset transformer condition: `mixed_cm_plus_thar`.

Files:

- Training file: `data/processed/mixed_train_cm_plus_thar__seed42.csv`
- Summary result: `results/mixed_cm_plus_thar_transformer_summary.csv`
- Detailed local predictions: `results/mixed_cm_plus_thar_transformer_predictions.csv`
- Report: `docs/mixed_cm_thar_training_report.md`
- Calibration reports:
  - `docs/calibration_mixed_cm_thar_mbert_report.md`
  - `docs/calibration_mixed_cm_thar_muril_report.md`

Checkpoints trained:

- `Models/mbert__train-mixed_cm_plus_thar__seed42__e2`
- `Models/muril__train-mixed_cm_plus_thar__seed42__e2`

Key results:

- mBERT trained on CM+THAR performed strongly on CM and THAR:
  - CM Macro F1 75.6%, positive recall 67.3%.
  - THAR Macro F1 75.6%, positive recall 76.9%.
- mBERT trained on CM+THAR was weak on Kaggle:
  - Kaggle Macro F1 47.3%, positive recall 26.5%.
- MuRIL trained on CM+THAR collapsed to all-negative predictions on Kaggle, CM, and THAR:
  - zero predicted positives and zero true positives in all three primary evaluations.

Calibration finding:

- mBERT showed real probability separation between true positives and true negatives.
- MuRIL assigned almost every example a positive probability near 0.4456, regardless of label.
- This differs from the earlier Kaggle+CM MuRIL case, where lowering the threshold recovered useful positive recall. Here, validation-selected threshold transfer did not help.

Interpretation:

- CM+THAR supports the dataset-situation argument: mixing Indian-context offensive data and targeted religious hate helps mBERT on CM/THAR but does not generalize to Kaggle-style general Hinglish hate.
- MuRIL's earlier matched THAR advantage does not automatically survive mixed-label training.
- This condition strengthens the need for multi-seed checks before making final claims about model stability.

## Mixed Kaggle+THAR Training On 2026-07-04

Ran the third two-source mixed-dataset transformer condition: `mixed_kaggle_plus_thar`.

Files:

- Training file: `data/processed/mixed_train_kaggle_plus_thar__seed42.csv`
- Summary result: `results/mixed_kaggle_plus_thar_transformer_summary.csv`
- Detailed local predictions: `results/mixed_kaggle_plus_thar_transformer_predictions.csv`
- Report: `docs/mixed_kaggle_thar_training_report.md`
- Calibration reports:
  - `docs/calibration_mixed_kaggle_thar_mbert_report.md`
  - `docs/calibration_mixed_kaggle_thar_muril_report.md`

Checkpoints trained:

- `Models/mbert__train-mixed_kaggle_plus_thar__seed42__e2`
- `Models/muril__train-mixed_kaggle_plus_thar__seed42__e2`

Internal mixed-validation results:

- mBERT: Macro F1 72.1%, positive F1 69.2%.
- MuRIL: Macro F1 73.4%, positive F1 70.4%.

Cross-dataset default-threshold results:

- mBERT: Kaggle Macro F1 68.2%, CM 54.1%, THAR 74.9%.
- MuRIL: Kaggle Macro F1 66.6%, CM 59.3%, THAR 76.5%.

Calibration finding:

- Neither model collapsed.
- mBERT and MuRIL both showed meaningful separation between true positives and true negatives.
- Validation-selected threshold transfer did not create a universal improvement, so the behavior is not mainly a default-threshold artifact.

Interpretation:

- Kaggle+THAR is the first mixed condition where MuRIL recovers from earlier mixed-training instability.
- mBERT remains slightly stronger on Kaggle-style general Hinglish hate.
- MuRIL is stronger on THAR and CM in this condition, possibly because THAR dominates the mixed training file and because MuRIL's Indic pretraining may help with Indian-context religious/cultural cues.
- The result strengthens the central research argument: mBERT versus MuRIL cannot be answered as a single universal winner; the answer changes with dataset mixture, label definition, and evaluation situation.

## Mixed All-Three Training On 2026-07-05

Ran the all-source mixed-dataset transformer condition: `mixed_all_three`.

Files:

- Training file: `data/processed/mixed_train_all_three__seed42.csv`
- Summary result: `results/mixed_all_three_transformer_summary.csv`
- Detailed local predictions: `results/mixed_all_three_transformer_predictions.csv`
- Report: `docs/mixed_all_three_training_report.md`
- Calibration reports:
  - `docs/calibration_mixed_all_three_mbert_report.md`
  - `docs/calibration_mixed_all_three_muril_report.md`
- Updated threshold report: `docs/threshold_transfer_report.md`
- Updated mixed-training figures:
  - `results/result_analysis/mixed_training_macro_f1.png`
  - `results/result_analysis/mixed_training_muril_minus_mbert.png`

Checkpoints trained:

- `Models/mbert__train-mixed_all_three__seed42__e2`
- `Models/muril__train-mixed_all_three__seed42__e2`

Training data composition:

- 16,539 rows total.
- 9,388 negative and 7,151 positive rows.
- Sources: THAR 9,239 rows, Kaggle 3,824 rows, CM 3,476 rows.
- Important caveat: the all-three mix is THAR-heavy, so all-three performance may lean toward THAR-style targeted religious-hate behavior.

Internal mixed-validation results:

- mBERT: Macro F1 72.4%, positive F1 67.9%, positive recall 65.5%.
- MuRIL: Macro F1 73.7%, positive F1 69.6%, positive recall 67.9%.

Cross-dataset default-threshold results:

- mBERT: Kaggle Macro F1 68.9%, CM 74.5%, THAR 74.0%.
- MuRIL: Kaggle Macro F1 67.2%, CM 74.2%, THAR 76.2%.

Calibration finding:

- Neither checkpoint collapsed.
- mBERT had a wider positive-probability range; MuRIL had a compressed range.
- Validation-selected thresholds were close to default: mBERT 0.47 and MuRIL 0.42.
- Threshold transfer only slightly changed all-three Macro F1, so the observed dataset differences are not mainly threshold artifacts.

Interpretation:

- All-three training gives the most balanced mixed result so far.
- mBERT remains slightly stronger on Kaggle and CM.
- MuRIL remains stronger on THAR.
- Cross-dataset robustness is improved compared with some pairwise failures, but Kaggle positive recall remains weak for both models.
- The result supports the conditional paper claim: model superiority depends on dataset situation, label definition, and source balance.

## Matched Multi-Seed Training Started On 2026-08-15

Purpose:

- Address the research-rigor weakness that earlier controlled transformer results mostly used one random seed.
- Begin with matched conditions, as recommended by the advisor feedback: same dataset used for training and evaluation, repeated across seeds.
- Start small rather than launching every dataset blindly, because local transformer checkpoints consume disk space and training time.

Implementation:

- Added `scripts/aggregate_matched_multiseed.py`.
- The script reads each checkpoint's `eval_metrics.json`, saves per-seed CSV output, computes mean and standard deviation, writes a report, and generates a Macro F1 error-bar figure.
- Seeds selected for the first complete block: `42`, `7`, and `13`.
- Seed `42` checkpoints already existed; seeds `7` and `13` were newly trained for the Kaggle matched condition.

Kaggle matched multi-seed results:

| Dataset | Model | Seeds | Accuracy mean | Accuracy std | Positive recall mean | Positive recall std | Positive F1 mean | Positive F1 std | Macro F1 mean | Macro F1 std |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kaggle_hinglish_hate` | mBERT | 42, 7, 13 | 71.6% | 2.4% | 46.9% | 8.5% | 56.1% | 4.1% | 67.5% | 2.1% |
| `kaggle_hinglish_hate` | MuRIL | 42, 7, 13 | 68.1% | 3.1% | 25.1% | 8.5% | 37.6% | 9.9% | 58.1% | 5.7% |

Saved outputs:

- `results/multiseed/matched_multiseed_per_seed.csv`
- `results/multiseed/matched_multiseed_summary.csv`
- `docs/matched_multiseed_results.md`
- `results/result_analysis/matched_multiseed_macro_f1.png`
- `results/result_analysis/matched_multiseed_macro_f1.svg`

Interpretation:

- On the matched Kaggle Hinglish hate condition, mBERT's advantage over MuRIL persists across three seeds.
- mBERT has higher mean Macro F1 and much higher mean positive-class recall.
- MuRIL is more seed-sensitive here: its Macro F1 standard deviation is larger, and its positive F1 varies substantially.
- This strengthens the earlier single-seed claim that mBERT is the better model for this Kaggle Hinglish hate situation.
- The claim is still dataset-specific. It should not be generalized to THAR or mixed-source settings without completing the same multi-seed check there.

Run-control note:

- A broader automatic loop was stopped intentionally after the Kaggle seed-7 pair because the user said the multi-seed work did not need to happen all at once.
- The interrupted CM seed-7 run did not produce a completed checkpoint and should not be treated as a result.

## CM Matched Multi-Seed Completed On 2026-08-18

Purpose:

- Continue the advisor-recommended multi-seed stability check after completing the Kaggle matched block.
- Test the matched CM code-mixed/offensive condition under the same three seeds: `42`, `7`, and `13`.
- Keep this condition separate from Kaggle in interpretation because CM's positive label is offensive/hate-adjacent rather than identical to strict hate speech.

Checkpoints used:

- `Models/mbert__train-cm_splits_codemixed__seed42__e2`
- `Models/mbert__train-cm_splits_codemixed__seed7__e2`
- `Models/mbert__train-cm_splits_codemixed__seed13__e2`
- `Models/muril__train-cm_splits_codemixed__seed42__e2`
- `Models/muril__train-cm_splits_codemixed__seed7__e2`
- `Models/muril__train-cm_splits_codemixed__seed13__e2`

CM matched multi-seed results:

| Dataset | Model | Seeds | Accuracy mean | Accuracy std | Positive recall mean | Positive recall std | Positive F1 mean | Positive F1 std | Macro F1 mean | Macro F1 std |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cm_splits_codemixed` | mBERT | 42, 7, 13 | 79.6% | 2.0% | 70.7% | 1.3% | 71.1% | 2.0% | 77.7% | 1.9% |
| `cm_splits_codemixed` | MuRIL | 42, 7, 13 | 78.8% | 1.9% | 64.4% | 8.3% | 68.1% | 3.8% | 76.1% | 2.3% |

Per-seed notes:

- mBERT seed `7`: Macro F1 75.5%, positive recall 70.7%.
- mBERT seed `13`: Macro F1 78.8%, positive recall 72.0%.
- mBERT seed `42`: Macro F1 78.7%, positive recall 69.3%.
- MuRIL seed `7`: Macro F1 78.6%, positive recall 72.7%.
- MuRIL seed `13`: Macro F1 74.2%, positive recall 64.7%.
- MuRIL seed `42`: Macro F1 75.4%, positive recall 56.0%.

Updated saved outputs:

- `results/multiseed/matched_multiseed_per_seed.csv`
- `results/multiseed/matched_multiseed_summary.csv`
- `docs/matched_multiseed_results.md`
- `results/result_analysis/matched_multiseed_macro_f1.png`
- `results/result_analysis/matched_multiseed_macro_f1.svg`

Interpretation:

- CM does not show the same severe MuRIL weakness seen on the Kaggle matched condition.
- mBERT still has the higher mean Macro F1, but the gap is small: 77.7% for mBERT versus 76.1% for MuRIL.
- The safer claim is that mBERT has a narrow matched-CM advantage, while both transformers are competitive on this dataset.
- MuRIL's positive recall is less stable across seeds. Its positive recall ranges from 56.0% to 72.7%, while mBERT stays tightly grouped around 69.3% to 72.0%.
- This matters for hate/offensive detection because lower positive recall means more positive examples are missed.
- Compared with Kaggle, both models perform much better on CM. This likely reflects a combination of dataset label definition, split structure, and the fact that CM's positive class may include broader offensive language rather than only stricter hate speech.
- The paper should present Kaggle and CM as separate dataset situations, not as interchangeable tests of the same exact phenomenon.

## THAR Matched Multi-Seed Completed On 2026-08-19

Purpose:

- Complete the advisor-recommended matched multi-seed block for the third main dataset.
- Test whether the earlier THAR result, where MuRIL beat mBERT, survives seeds `7`, `13`, and `42`.
- Keep THAR separate from Kaggle and CM because its positive label is targeted AntiReligion hate, not a general Hinglish hate/offensive label.

Dataset and split note:

- File: `data/processed/thar_religion.csv`.
- Rows: 11,549.
- Label distribution: 6,095 non-hate and 5,454 targeted religious-hate positives.
- The processed THAR file does not contain a fixed split column, so each seed used a stratified 80/20 split: `stratified_80_20_seed7`, `stratified_80_20_seed13`, and `stratified_80_20_seed42`.

THAR matched multi-seed results:

| Dataset | Model | Seeds | Accuracy mean | Accuracy std | Positive recall mean | Positive recall std | Positive F1 mean | Positive F1 std | Macro F1 mean | Macro F1 std |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `thar_religion` | mBERT | 42, 7, 13 | 74.7% | 0.1% | 79.3% | 2.0% | 74.7% | 0.4% | 74.7% | 0.1% |
| `thar_religion` | MuRIL | 42, 7, 13 | 76.5% | 1.3% | 79.7% | 0.6% | 76.2% | 1.1% | 76.5% | 1.3% |

Per-seed notes:

- mBERT seed `7`: Macro F1 74.6%, positive recall 78.6%.
- mBERT seed `13`: Macro F1 74.6%, positive recall 81.5%.
- mBERT seed `42`: Macro F1 74.8%, positive recall 77.7%.
- MuRIL seed `7`: Macro F1 76.3%, positive recall 79.7%.
- MuRIL seed `13`: Macro F1 75.3%, positive recall 79.2%.
- MuRIL seed `42`: Macro F1 77.9%, positive recall 80.3%.

Updated saved outputs:

- `results/multiseed/matched_multiseed_per_seed.csv`
- `results/multiseed/matched_multiseed_summary.csv`
- `docs/matched_multiseed_results.md`
- `results/result_analysis/matched_multiseed_macro_f1.png`
- `results/result_analysis/matched_multiseed_macro_f1.svg`

Interpretation:

- MuRIL wins THAR across all three seeds, so the earlier THAR advantage was not only a seed-42 accident.
- The advantage is smaller after averaging: MuRIL Macro F1 76.5% versus mBERT 74.7%.
- mBERT is extremely stable on THAR, with only 0.1 percentage-point Macro F1 standard deviation.
- MuRIL has slightly higher mean positive recall and positive F1, but more Macro F1 variation.
- This is the strongest current evidence that MuRIL can be better when the dataset situation is targeted religious hate.
- It should not be written as "MuRIL is generally better for Indian hate speech." The correct paper phrasing is that MuRIL performs better on the THAR targeted religious-hate condition, while mBERT remains stronger on Kaggle and narrowly stronger on CM.

Documentation update:

- Added `docs/project_reference_summary.md` as a single start-here reference page for project defense and paper writing.
- Updated `docs/project_defense_notes.md` so the main matched results now use three-seed mean and standard deviation instead of older one-seed numbers.

## Advisor-Facing Documentation Update On 2026-08-25

Purpose:

- Apply advisor feedback after the matched multi-seed experiments.
- Make the project easier to defend quickly without overstating publication status.
- Keep GitHub documentation aligned before scaling further experiments.

Changes made:

- Added a `Project In 60 Seconds` section to `README.md` with the current research question, datasets, main matched multi-seed results, and core interpretation.
- Updated `docs/research_rigor_roadmap.md` to mark matched multi-seed evaluation as completed for Kaggle, CM, and THAR using seeds `7`, `13`, and `42`.
- Updated `docs/research_rigor_roadmap.md` to mark mixed-dataset training as completed where applicable for the current single-seed mixed matrix, while keeping the remaining multi-seed gap explicit.
- Updated the paper draft wording from a generic/final-sounding draft label to `Working Paper Draft v0.2 - August 25, 2026`.
- Created a one-page review PDF at `output/pdf/one_page_research_summary.pdf`.
- Added `reportlab` to `requirements.txt` because both paper-generation scripts now depend on it.

One-page summary contents:

- Research question.
- Dataset situations for Kaggle Hinglish Hate, CM Code-mixed, and THAR Religion.
- Method summary for matched, cross-dataset, and mixed-training evaluation.
- Main matched multi-seed result table.
- Current interpretation.
- Limitations.
- Specific feedback requested from an advisor or reviewer.

Verification:

- Confirmed `output/pdf/one_page_research_summary.pdf` has exactly one page.
- Rendered the PDF to PNG and visually checked that the page is readable, unclipped, and not mislabeled as a published paper.

## Application Research Draft Authorship Update On 2026-08-27

Purpose:

- Create a polished application research paper draft without overstating authorship, rigor, or publication status.
- Make the AI-assisted nature of the project explicit while keeping Om responsible for review, interpretation, and defense.
- Preserve `paper/paper_draft.md` as earlier draft history instead of overwriting it.

Files added:

- `paper/application_research_draft.md`
- `paper/one_page_research_summary.md`
- `docs/ai_assistance_and_student_responsibility.md`

Draft framing:

- The central claim is conditional: mBERT performs better on matched Kaggle Hinglish hate and CM code-mixed/offensive settings, while MuRIL performs better on THAR targeted religious hate.
- Matched multi-seed results are treated as the strongest evidence.
- Cross-dataset and mixed-training results are labeled as mostly single-seed exploratory evidence.
- The 79-row diagnostic probe is excluded from primary conclusions because its provenance is uncertain.
- TF-IDF baselines are included as an important guard against overclaiming transformer superiority.

Review markers:

- Added internal review markers for places where Om should personally verify wording, citation/license details, cross-dataset result status, and final manual error examples before sharing the draft externally. These were later moved out of the public draft during arXiv-readiness cleanup.

## Tools Note Simplified On 2026-08-28

Purpose:

- Replace the long AI-assistance disclosure with a concise tools note.
- Keep the wording honest without over-emphasizing AI use in the paper or README.

Changes made:

- Replaced the long AI-assistance section in `paper/application_research_draft.md` with a short `Tools Note`.
- Reduced `docs/ai_assistance_and_student_responsibility.md` to the one-line tools note plus an oral-defense responsibility reminder.
- Updated `paper/build_paper_pdf.py` so regenerated paper PDFs use the concise `Tools Note` wording.

## arXiv Readiness Checks On 2026-10-04

Purpose:

- Prepare the application research draft for possible arXiv submission.
- Remove public draft review markers while preserving the checks internally.
- Make the evaluation-split/best-epoch limitation explicit.
- Verify dataset citation and permission status as far as public metadata allows.

Findings:

- `experiments/train_transformer.py` uses `load_best_model_at_end=True` and `metric_for_best_model="f1_macro"`, so the matched evaluation split also guided best-epoch selection.
- The matched results should therefore be described as selection-set scores, not untouched final-test scores.
- Kaggle API metadata lists the Kaggle source license as `MIT`.
- GitHub API reports no detected license for `shikharras/cm-hate-speech-detection`.
- GitHub API reports no detected license for `aakash-dl/THAR`.
- THAR paper metadata lists authors Deepawali Sharma, Aakash Singh, and Vivek Kumar Singh, DOI `10.1145/3653017`.

Changes made:

- Updated `paper/application_research_draft.md` to remove public review markers and add the selection-set caveat.
- Updated `paper/one_page_research_summary.md` to remove the public review marker and add the selection-set/license caveats.
- Added `docs/internal_arxiv_checks.md` to keep detailed checks available internally.
- Updated `docs/dataset_registry.md` with current citation and permission status.
- Updated `paper/references.bib` with the THAR author list available from public metadata.

## Manuscript Claim-Strength Cleanup On 2026-10-04

Purpose:

- Incorporate review feedback before any public/arXiv-facing draft.
- Make `paper/application_research_draft.md` the authoritative manuscript and bring stale LaTeX/PDF sources closer to it.
- Remove public-facing drafting instructions and soften claims that sounded causal or statistically stronger than the evidence supports.

Changes made:

- Replaced broad `wins`, `outperforms`, and `performs better` wording in the main manuscript with `higher observed scores under this setup` style language.
- Added the limitation that the experiments do not isolate whether script, platform, topic, label definition, or source balance caused each model difference.
- Clarified internally and publicly that an untouched final test set is recommended for stronger evidence, not a universal arXiv submission requirement.
- Converted the manual-error-example TODO into a limitation rather than leaving it as an instruction inside the manuscript.
- Updated `paper/main.tex`, `paper/overleaf_self_contained.tex`, and PDF builders so the paper-facing outputs no longer describe mixed-dataset training as future work.

Interpretation impact:

- The result story did not change: mBERT has higher observed matched scores on Kaggle and a small observed advantage on CM; MuRIL has higher observed matched scores on THAR.
- The claim strength changed: CM/THAR gaps should be treated as observed differences, not statistically established reliable superiority, until confidence intervals or significance tests are added.
- Cross-dataset robustness remains the central finding, but causal explanations remain hypotheses rather than proven mechanisms.

## Hugging Face Private Archive On 2026-09-15

- Uploaded 26 named experiment checkpoints to 14 private repositories under `OmTheLast`, grouped in the private Hugging Face collection linked from `docs/huggingface_release.md`.
- Preserved seeds 7, 13 and 42 where available; `main` defaults to seed 42. Initial/debug checkpoints were excluded.
- Exported model cards, tokenizers, readable class labels, saved evaluation results, training metadata and SHA-256 provenance. Original checkpoint files were not edited.
- Reconstructed missing metadata for the two seed-42 Kaggle exports, distinguishing recorded settings from historical defaults.
- All 26 exports passed local loading/inference checks and remote file-hash/revision verification. One checkpoint from each model family also passed a full remote download/inference comparison.
- Cards disclose split changes across Kaggle/THAR seeds, reuse of evaluation data for best-epoch selection, label mismatch, and the two MuRIL mixture failure cases. The 79-row diagnostic probe is excluded from primary results.
- Public-release licensing remains under review. Kaggle metadata lists MIT; CM and THAR repositories have no detected license in the recorded source check.
- Release script, completion manifest, collection record, runtime validation and source-license observations are saved locally under `scripts/` and `docs/`.

## Public Release and Repository Presentation On 2026-09-15

- Made the collection and all 14 model repositories public and ungated; preserved all 26 checkpoints and named seed revisions.
- Added upstream base-model license text and attribution while retaining the documented uncertainty around fine-tuned-model and training-source licensing.
- Shortened both GitHub research overviews and About descriptions, with links between the earlier baseline, expanded comparison and public model collection.
- Moved setup and experiment commands into `docs/running_experiments.md`; retained results, evaluation caveats and reproducibility links in the main README.
- Updated the collection title and summary; model cards now show a concise overview and score table, with expandable loading, evaluation and provenance sections.
- Preserved original weights and tracked metadata-only release commits in the manifest. Final public revision and file-hash checks are recorded per checkpoint.
# 2026-10-08: Manuscript Evidence And Export Audit

Reviewed attached findings against source code and saved artifacts. Confirmed
that historical "manual" tags were generated by rules, not verified human
annotation. Of 285 sampled rows, 191 were transfer rows and all 191 received
cross_dataset_label_mismatch automatically. The 67.0% figure describes sample
composition, not causal attribution. Corrected the manuscript and defense notes.

Replaced independently maintained paper exports with a shared Markdown source
and build_manuscript.py. The eight-page PDF and both LaTeX exports now include
the same three-seed table, mixed-training section, split caveats and figures.
Verified saved Macro F1 means/stds and rendered every PDF page for inspection.
Python compilation checks passed. No training or prediction results changed.

Corrected THAR from conference proceedings to journal article using publisher
metadata in Crossref. Added exact data placement and 18-job reproduction
instructions, including CM source-split flags. Remaining research gaps include
untouched final evaluation, independent human error review, confidence intervals,
and repeated-seed transfer/mixed experiments.

## 2026-11-16: Research Paper Moved To Authoritative LaTeX

Request: prepare the research paper in LaTeX and remove the v0.5 manuscript.

Updated the existing open `paper/main.tex` in place with a proper title,
abstract, numbered sections, dataset citations, methods, six numerical tables,
four existing figures, discussion, limitations, reproducibility pointers and
the exact one-line Tools Note. Added the complete seed-42 transfer matrix,
all four mixed-source result tables and selected validation-threshold results
from saved outputs. No training, inference or numerical result files changed.

The paper distinguishes three-seed selection-set scores from exploratory
single-seed evidence. It explains the 424-row matched versus 415-row
deduplicated CM evaluation, source-dependent label meanings, differing mixed
pool sizes, automated error tags, and the lack of a controlled script effect.
Threshold recovery is reported with reconstruction and split-overlap caveats.

Removed `paper/application_research_draft.md` and its obsolete generated PDF;
their previous contents remain in Git history. `main.tex` is now authoritative.
The historical Overleaf entry point includes it rather than maintaining a
second paper. The old build command now checks tables and never overwrites
paper sources or generates another PDF. Updated active README/project pointers.

Verification: the built-in desktop LaTeX compiler returned success for
`paper/main.tex` with repository-root supporting assets. The read-only checker
matched 31 result rows to saved CSVs and checked all citation keys, cross
references and four PNG figure paths. No separate PDF was compiled/exported.
The current editor remained open. Remaining research gaps are unchanged.

## 2026-12-01: evaluation redesign, data audit only

The [split audit](split_audit_v1.md) records proposed fixed assignments,
CM cross-split clusters, an unreviewed candidate queue and token-length
differences. Public outputs contain aggregates and checksums only. No models
were trained or tested. Decisions on exclusions and the token limit are open.

## 2026-12-12: matched v2, first validation checkpoint

The [protocol](matched_v2_protocol.md) was committed as 1659b8d before
training. It freezes the audited assignments and sets a 256-token limit.
The [two reference classifiers](../results/matched_v2/baseline_validation.csv)
ran on every dataset. The [Kaggle pilot](../results/matched_v2/pilot_epoch1_validation.csv)
paused both four-epoch runs after epoch one, with seed 101 and rate 2e-5.

| Kaggle validation, 709 rows | Macro F1 | Harmful caught / 277 | False alarms / 432 |
|---|---:|---:|---:|
| TF-IDF logistic regression | 63.6% | 150 | 117 |
| TF-IDF linear SVM | 62.7% | 140 | 110 |
| mBERT, epoch 1 | 65.7% | 117 | 49 |
| MuRIL, epoch 1 | 37.9% | 0 | 0 |

MuRIL predicted only non-hate. Its 60.9% accuracy is simply the fraction
of non-hate labels, not evidence of detecting hate. mBERT had higher
macro F1 but caught 33 fewer positives than logistic regression. Neither
the one-class outcome nor the ranking establishes how the selected models
will perform after tuning. These are validation results, not test scores.
No final-test predictions were made. Resume both schedules unchanged.

## 2026-12-12: Kaggle matched v2, epochs 2-4

The [fixed protocol](matched_v2_protocol.md) uses the Kaggle Hinglish
subset (hate vs non-hate), seed 101 and initial learning rate 2e-5 for
this tuning pair. Training resumed from step 208 of 832 rather than
restarting the schedule. Each epoch covers 3,314 training comments.
Validation uses the same 277 positive and 432 negative examples each time.

MuRIL first predicted both classes in epoch 2. Of its 41 positive calls,
39 were correct (95.1% precision), but it missed 238 of 277 positives.
In epoch 3 it retained all 39 hits and added 62, with 34 new false alarms.
In epoch 4 it lost one hit and removed five false alarms. Epoch 4 had
the highest validation macro F1 (64.2%), while epoch 3 had slightly higher
positive recall (36.5% vs 36.1%). This is evidence of recovery from
one-class predictions for one setting, not a general rule about epoch 2.
More updates and a declining learning rate occurred together; this run
cannot separate their effects.

| Epoch | mBERT macro F1 | Caught / false alarms | MuRIL macro F1 | Caught / false alarms |
|---|---:|---:|---:|---:|
| 1 | **65.7%** | 117 / 49 | 37.9% | 0 / 0 |
| 2 | 65.2% | 98 / 19 | 51.4% | 39 / 2 |
| 3 | 64.6% | 122 / 66 | 63.8% | 101 / 36 |
| 4 | 65.3% | 156 / 112 | **64.2%** | 100 / 31 |

Bold marks the selected epoch for this setting only. The [epoch table](../results/matched_v2/kaggle_lr2e-05_seed101_validation.csv)
also counts gains and losses relative to the preceding epoch. mBERT's
fourth epoch found 39 more positives than its first, but with 63 more
false alarms. Its highest macro F1 came from epoch 1, ahead of MuRIL's
selected epoch by 1.48 percentage points. This is not a final test gap.

The [paired decisions](../results/matched_v2/kaggle_lr2e-05_seed101_selected_overlap.csv)
use 1 for hate and 0 for non-hate. Both selected checkpoints caught 95
positives, only mBERT caught 22, only MuRIL caught five and both missed
155. Of 432 negatives, both flagged 22, only mBERT flagged 27 and only
MuRIL flagged nine. No final-test predictions or threshold changes.
Reproduce locally with `.venv/bin/python experiments/verify_matched_pilot.py`
while both run directories and baseline predictions remain available.

## 2026-12-12: Kaggle tuning seed 202 at 2e-5

Under the [matched protocol](matched_v2_protocol.md), seeds 101 and 202
are for tuning only. Seeds 7, 13, 42, 73 and 97 remain reserved. Same
3,314 training and 709 validation rows, 256-token limit, four epochs,
initial rate 2e-5, no change to the classification threshold.

| Epoch | mBERT macro F1 | Caught / false alarms | MuRIL macro F1 | Caught / false alarms |
|---|---:|---:|---:|---:|
| 1 | 63.8% | 92 / 19 | 37.9% | 0 / 0 |
| 2 | 66.0% | 130 / 68 | 64.1% | 98 / 28 |
| 3 | 65.7% | 141 / 87 | 64.8% | 98 / 22 |
| 4 | **67.1%** | 139 / 73 | **65.6%** | 115 / 46 |

Both selected epoch four. MuRIL first predicted both classes at epoch
two on both seeds, but recovered 98 positives here versus 39 at seed 101.
mBERT's selected epoch moved from one to four. Its selected lead was
1.48 points at seed 101 and 1.42 at seed 202. The similar gaps do not
establish statistical reliability. Across the two tuning seeds the mean
validation macro F1 was 66.38% for mBERT and 64.93% for MuRIL. No test
rows were scored. All 16 epoch metrics were checked against local predictions.

### Kaggle tuning: 3e-5

Both mBERT runs selected epoch 2 (66.01% and 67.67% macro F1). Both
MuRIL runs selected epoch 4 (62.83% and 67.58%). MuRIL again moved from
zero positive predictions at epoch 1 to both classes at epoch 2. Its
selected score fell at seed 101 and rose at seed 202 relative to 2e-5.
Its mean rose just 0.28 percentage points while its between-seed sample
SD increased from 1.01 to 3.36 points. This is not a consistent benefit
of a higher learning rate. Means are over two tuning runs, not test scores.

### Kaggle tuning: 5e-5

MuRIL predicted positives in epoch 1 at both seeds (24 and 25 true
positives without false alarms), unlike 2e-5 and 3e-5. Its selected
checkpoints (epochs 3 and 4) both caught 96 of 277 positives, with 26
and 27 false alarms. Earlier positive calls did not yield better mean
validation macro F1: 63.84% for MuRIL and 65.44% for mBERT at 5e-5,
both below their respective means at 2e-5 and 3e-5.

### Kaggle tuning complete: 1e-5 and rate selection

All 16 runs completed under the [fixed protocol](matched_v2_protocol.md).
The [epoch table](../results/matched_v2/kaggle_tuning_epochs.csv) includes
all 64 validation outcomes, including collapses. The [rate table](../results/matched_v2/kaggle_tuning_rates.csv)
summarizes each run's highest validation macro F1 (earliest tie), then
averages the two tuning seeds. Values below are percentages, mean +/- sample
SD. Bold indicates the chosen rate within each model.

| Rate | mBERT | MuRIL | First MuRIL positive prediction, epoch (101 / 202) |
|---|---:|---:|---:|
| 1e-5 | **67.94 +/- 0.35** | 46.99 +/- 0.00 | 4 / 3 |
| 2e-5 | 66.38 +/- 0.97 | 64.93 +/- 1.01 | 2 / 2 |
| 3e-5 | 66.84 +/- 1.17 | **65.20 +/- 3.36** | 2 / 2 |
| 5e-5 | 65.44 +/- 0.52 | 63.84 +/- 0.08 | 1 / 1 |

At 1e-5, mBERT selected epochs 3 and 4. MuRIL selected epochs 4 and 3.
The two MuRIL runs flagged exactly the same 25 validation rows, all
positive, missing 252 others. A post-hoc row comparison found that
MuRIL's first-epoch flags at 5e-5 were a subset (24/25, seed 101) or an
exact match (25/25, seed 202) of this set. This overlap is exploratory;
the content or cause of the shared predictions was not established.

MuRIL showed one-class outputs in 9 of 32 validation epochs, across six
of eight runs; mBERT had none. No selected checkpoint predicted just one
class. Higher rates coincided with earlier positive predictions here, but
the highest rate did not maximize macro F1. The selected MuRIL rate beat
2e-5 by only 0.28 points on average and varied more between seeds.
Use 1e-5 for mBERT and 3e-5 for MuRIL in the subsequent Kaggle final runs.
This does not determine the rates for CM or THAR. These are tuning data,
not independent test results or evidence of statistical significance.

## December 13, 2026: distinguishing word-list hits from comment detection

The [source audit](source_audit_v2.md) revises the interpretation of
the first-positive column above. All 25 one-word validation entries came
from Kaggle's positive-only profanity list. Excluding them from scoring
revealed five additional all-negative MuRIL epochs (14/32 instead of
9/32). Neither 1e-5 run found a positive TSV comment in four epochs.
At 2e-5, 3e-5 and 5e-5 the first correct TSV flags came in epoch two
for both seeds. mBERT caught every list entry in all 32 epochs and
never collapsed on TSV. The preferred rates did not change.

Both models also flagged ordinary words in isolation. Repetition and
sentence frames show that a strict one-word rule is not enough to explain
the predictions. The 5e-5 epoch-one weights were unavailable for new
probes. CM and THAR did not show a comparable list in the available
training and validation fields. No retraining or test scoring took place.
The [protocol](matched_v2_protocol.md) retains the original comparison and
adds a separate, not yet run, TSV-only condition.

## December 16, 2026: retraining without the Kaggle word list

All 16 TSV-only tuning runs were verified against saved validation
predictions after cleanup. This comparison uses **the same 684 comments**
for both training conditions, including epoch selection. Scores are mean
validation macro F1 (%) across tuning seeds 101 and 202. Each cell shows
training with both sources / training with TSV only.

| Rate | mBERT | MuRIL |
|---|---:|---:|
| 1e-5 | 65.53 / 63.34 | 38.71 / 38.71 |
| 2e-5 | 63.87 / 63.62 | 61.62 / 58.35 |
| 3e-5 | 64.19 / 65.00 | 62.49 / 61.86 |
| 5e-5 | 62.28 / 64.50 | 60.13 / 49.77 |

Both TSV-only models selected 3e-5. The original grid remains unchanged.
TF-IDF logistic regression and SVM scored 61.73% and 60.36% on TSV-only
validation. mBERT one-class epochs increased from 0 to 1 of 32 and MuRIL
from 14 to 22 of 32. At 2e-5, MuRIL first caught positive comments at
epoch four instead of two in both seeds. At 3e-5 it still did so in epoch
two. At 5e-5, one TSV-only MuRIL seed never caught a positive comment.

On the eight original probe configurations, both-source checkpoints
flagged 40/40 ordinary isolated words each. TSV-only checkpoints flagged
0/40 each. Both-source checkpoints flagged all 25 isolated list words;
TSV-only checkpoints flagged none. A follow-up at mBERT's new rate, 3e-5,
found 40 and 39 ordinary flags before versus zero in both seeds after.
At 3e-5 both models also detected positive comments, so the probe change
there cannot be explained by predicting only negatives on validation.
The words are repeated across runs, not independent observations. This
supports a training-source effect on this probe, not guaranteed better
moderation. Class balance, training steps and selected epochs also vary.

[Matched rates](../results/matched_v2/kaggletsv_matched_rates.csv) |
[Epochs](../results/matched_v2/kaggletsv_matched_epochs.csv) |
[Probes](../results/matched_v2/kaggletsv_matched_probes.csv)

## December 16, 2026: CM validation tuning

With 2,874 training and 381 validation examples, the highest two-seed
mean macro F1 for mBERT was 77.01% (5e-5), compared with 76.73% at 3e-5.
MuRIL selected 2e-5 at 72.36%. Its 3e-5 run with seed 202 reached 77.10%,
but seed 101 selected all-negative predictions (38.84%) at both 3e-5 and
5e-5. MuRIL predicted one class in 14/32 epochs, mBERT in 0/32. TF-IDF
logistic regression scored 72.72% and the linear SVM 74.08%. The best
individual run would have suggested a different MuRIL setting.

All 16 runs and 64 epoch scores were verified after cleanup. These are
validation results, not final test scores. Reproduce with:

    .venv/bin/python experiments/kaggle_grid.py --dataset CM --run --compact

[Epochs](../results/matched_v2/cm_tuning_epochs.csv) |
[Rates](../results/matched_v2/cm_tuning_rates.csv)

## December 16, 2026: THAR interim validation results

Twelve of 16 tuning runs are complete. The 48 saved epochs cover 2e-5,
3e-5 and 5e-5 for both models and both tuning seeds. The first attempt
stopped before validation due to GPU memory pressure. After the
[padding adjustment](matched_v2_protocol.md#thar-memory-adjustment-december-16),
the full input checks found no change in unmasked training or validation
tokens for either tokenizer. The failed attempt contributed no scores.
The four 1e-5 runs remain pending. No learning rate has been selected
for THAR and no final test results are reported here.

The interim tables are preserved at commit `b7bf507`.

## December 16, 2026: THAR validation tuning complete

The remaining four 1e-5 runs completed. All 64 epochs across 16 runs
were verified on the same 1,733 validation comments. The original 48
epoch records did not change. Neither model predicted only one class in
any epoch. No final seeds or test predictions were used.

Mean validation macro F1 (%) across tuning seeds 101 and 202, selecting
the highest-scoring epoch within each run:

| Learning rate | mBERT | MuRIL |
|---|---:|---:|
| 1e-5 | **75.98** | 76.64 |
| 2e-5 | 75.49 | **76.73** |
| 3e-5 | 75.00 | 76.56 |
| 5e-5 | 73.48 | 75.09 |

The selected mBERT rate was 1e-5 (sample SD 0.80 percentage points,
positive recall 78.02%). MuRIL selected 2e-5 (SD 0.50 points, recall
78.33%). Its mean was only 0.09 points above its own 1e-5 result.
The observed gap between selected models was 0.75 points in MuRIL's
favor. TF-IDF logistic regression scored 70.67% and linear SVM 66.90%.

At 1e-5 in epoch one, MuRIL detected 617 and 565 of 819 THAR positives,
respectively, compared with 0/252 positive Kaggle TSV comments in both
seeds. The early all-negative behavior was not universal. Training size,
script, content and label definitions differ, so this does not isolate
the effect of script. Two tuning seeds cannot establish a reliable
advantage on unseen data.

[THAR epochs](../results/matched_v2/thar_tuning_epochs.csv) |
[THAR rates](../results/matched_v2/thar_tuning_rates.csv)

Recheck completed local runs without training:

    .venv/bin/python experiments/kaggle_grid.py --dataset THAR

## 2026-12-16: Kaggle final training, validation only

Mean validation macro F1 was 66.68% for mBERT and 58.37% for MuRIL.
MuRIL at seed 7 initially flagged only the 25 list entries. At seed 13
its validation flags went from 0 to 696 of 709 to 0 and 0. The earliest
best epoch was the first. The resulting all-negative checkpoint remains
in the comparison. All five mBERT selections predicted both classes.

[All 40 validation epochs](../results/matched_v2/kaggle_final_validation.csv) for seeds 7, 13, 42, 73 and 97
were checked after cleanup. Each run retained its best validation
checkpoint. No test scores informed these choices.

## December 16, 2026: CM final training, validation only

On the 381 CM validation rows, mBERT had a higher macro F1 for four
of five seeds, yet its mean was 68.51% (sample SD 16.63 points) versus
73.40% for MuRIL (SD 1.52). mBERT seed 73 predicted only negatives in
all four epochs; the tie rule kept epoch one. MuRIL seed 42 resumed from
step 100, detected 0, 55, 93 and 81 of 139 positives over the four epochs,
and selected epoch three. No run was excluded.

[All 40 validation epochs](../results/matched_v2/cm_final_validation.csv) were verified after cleanup.
No test predictions were used to select checkpoints.

## December 16, 2026: THAR final training, validation only

MuRIL scored higher in each of the five validation seed pairs. Its
mean macro F1 was 76.62% (sample SD 0.39 points), compared with 75.58%
(SD 0.55) for mBERT. Mean positive recall was 78.85% and 75.51%,
respectively. Neither model made one-class predictions in any epoch.
MuRIL seed 7 resumed from step 1500 of 2020 and selected epoch four.
These results do not isolate script from topic, data size or label policy.

[All 40 validation epochs](../results/matched_v2/thar_final_validation.csv) were verified after cleanup.
No test predictions were used to select checkpoints.

## December 17, 2026: KaggleTSV final training, validation only

Without list entries, mean validation macro F1 was 65.03% for mBERT
(sample SD 0.82 points) and 52.66% for MuRIL (SD 12.80). MuRIL selected
all-negative checkpoints for seeds 7 and 73 and made one-class predictions
in 13/20 epochs. mBERT did so in 0/20. The two-source Kaggle validation
set includes extra list entries, so the two sets of validation means do
not estimate the effect of removing the list on identical comments.

[All 40 validation epochs](../results/matched_v2/kaggletsv_final_validation.csv) were verified after cleanup.
No test predictions were used to select checkpoints.

## December 17, 2026: Held-out test results across five seeds

The selection lock was published at 743cd43 before inference. One test pass
produced 40 transformer and eight baseline prediction files. The tables
below use every seed. Scores are mean macro F1 in percent, with sample SD
in points. The gap is mBERT minus MuRIL, with a 95% paired row bootstrap
interval (10,000 draws). Each interval holds the five trained pairs fixed;
it does not include the uncertainty of training again.

| Training / evaluation | Rows | mBERT | MuRIL | Gap [interval] |
|---|---:|---:|---:|---:|
| Kaggle | 711 | 69.80 +/- 0.95 | 59.05 +/- 13.16 | +10.75 [8.56, 13.01] |
| CM | 403 | 69.65 +/- 17.09 | 75.35 +/- 2.52 | -5.70 [-8.85, -2.55] |
| THAR | 1,730 | 74.81 +/- 0.28 | 76.70 +/- 0.75 | -1.89 [-3.08, -0.71] |
| Kaggle with list / TSV | 673 | 66.16 +/- 1.41 | 55.32 +/- 10.96 | +10.85 [8.37, 13.31] |
| Kaggle TSV / TSV | 673 | 66.79 +/- 1.43 | 53.24 +/- 13.04 | +13.55 [11.19, 15.90] |

CM illustrates why averages and variation both matter. mBERT scored higher
in four pairs but at seed 73 predicted no positives and scored 39.22%.
Excluding that pair would reverse the ranking (77.26% versus 75.01%),
a sensitivity check only. The reported mean keeps it. Linear SVM reached
75.22%. On THAR all five pairs favored MuRIL. Kaggle MuRIL seed 13 and
TSV-only MuRIL seeds 7 and 73 also predicted only negatives.

On identical TSV rows, removing the list changed mBERT's mean by +0.62
points [-1.07, 2.41] and MuRIL's by -2.08 [-3.36, -0.82]. The same
test rows were used for both training conditions. These are changes in
the full procedure, not an isolated effect of length. Avoiding false
alarms on ordinary isolated words did not guarantee improved comment scores.

[Per-run results](../results/matched_v2/final_test_per_run.csv) |
[Means and baselines](../results/matched_v2/final_test_summary.csv) |
[Paired intervals](../results/matched_v2/final_test_paired.csv)

## December 17, 2026: THAR script sensitivity, secondary

Converted Devanagari-only comments to Latin and Latin-only comments to
Devanagari. Original decisions came from the frozen test pass. For each
model the same five checkpoints scored the converted rows. Flip rate is
the fraction of predictions that changed, averaged across seeds.

| Source | Model | Original F1 | Converted F1 | Change [95% paired row interval] | Flips |
|---|---|---:|---:|---:|---:|
| Devanagari | mBERT | 76.55 | 76.43 | -0.12 [-3.97, 3.82] | 19.39% |
| Devanagari | MuRIL | 80.25 | 77.06 | -3.19 [-6.46, -0.01] | 15.54% |
| Latin | mBERT | 74.97 | 72.67 | -2.30 [-4.21, -0.32] | 19.68% |
| Latin | MuRIL | 76.35 | 72.87 | -3.48 [-5.03, -1.94] | 16.09% |

Macro F1 is in percent, changes in points. All 1,658 eligible rows changed.
A six-row spot check showed imperfect transliteration including a common
Hindi word rendered as "ac" rather than "ek". English words also change.
No independent human semantic review was performed. These results do not
establish script as the cause of the THAR difference. The two directions
use different original comments. A stable mean can hide changed decisions.

[Coverage](../results/matched_v2/thar_conversion_coverage.csv) |
[Scores and truncation](../results/matched_v2/thar_script_contrast.csv)

## December 17, 2026: Working paper draft

The revised paper separates five-seed held-out results from the earlier
selection-set, transfer, training-mixture and threshold experiments.
The paired-seed figure shows all runs, including the all-negative
checkpoints. The draft also reports the word-list comparison and the
limitations of the automatic THAR script conversions.

The manuscript checker matched 43 rows against saved tables, resolved
citations and cross-references and checked three figures. The existing
LaTeX source compiled successfully in the editor. This is a research
draft, not a submission or publication.
