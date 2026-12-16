# Matched comparison v2 | December 12, 2026

Primary question: on each dataset, what is the difference in mean test
macro F1 (mBERT minus MuRIL) given equal tuning budgets? Report all three
comparisons. Macro F1 weights both classes equally. Positive F1, recall,
precision, confusion counts and one-class predictions are secondary.
The earlier experiments remain exploratory. Even the new test partitions
are drawn from previously studied datasets.

## Frozen data

Use the [audit rules, sources and counts](split_audit_v1.md) unchanged.
The file named proposed_assignments.csv is now fixed at the [recorded
checksum](../results/split_audit_v1/checksums.csv). Use identical membership
across seeds, models and TF-IDF baselines. No CM validation rows in training.
The input is original processed text, not the normalized matching key.

| Dataset | Train | Validation | Test | Excluded similar groups | Groups with both labels |
|---|---:|---:|---:|---:|---:|
| Kaggle | 3,314 | 709 | 711 | 21 | 3 |
| CM | 2,874 | 381 | 403 | 68 | 7 |
| THAR | 8,076 | 1,733 | 1,730 | 5 | 1 |

An AI-assisted inspection of masked excerpts and text differences across
94 groups found punctuation and mention changes, but also changed targets,
wording and added context. This is not independent human annotation. Of
the 68 CM groups, 31 spanned source partitions. Exclude all 257 candidate
rows consistently rather than adjudicate labels or claim every pair is a
duplicate. Separately exclude the 41 CM rows described in the audit.
This may underrepresent repeated slogans and ambiguous examples.

## Selection and evaluation

- Per dataset and model: tune 1e-5, 2e-5, 3e-5 and 5e-5 with seeds 101 and
  202. Start with the 2e-5 pair on Kaggle at seed 101. Pause both after
  epoch one to inspect recovery, not to change the grid. Resume the same
  four-epoch schedules. Use AdamW, weight decay 0.01, linear decay after
  10% warmup, batch size 16, dynamic padding and a shared cap of 256 tokens
  because of the THAR truncation audit. No threshold search; use argmax.
- Select the highest validation macro F1 epoch (earliest tie) for each
  run. Choose the rate with the highest two-seed mean of those scores
  (lower rate breaks exact ties). Record every one-class validation epoch
  and count runs with one-class selected checkpoints. Keep them in scores.
- Retrain from base weights at that rate on seeds 7, 13, 42, 73 and 97,
  with the same epoch rule. Fit the existing TF-IDF logistic and linear
  SVM recipes on train only. Lock all choices and verify scoring code on
  synthetic data before one separate test pass; never select on test.
- Report mean and sample SD over training seeds. For each dataset use
  10,000 paired bootstrap draws (seed 42): sample test rows with replacement,
  using the same row indices for both models and all seeds, and recompute
  the mean paired macro F1 gap. Report the 2.5th and 97.5th percentiles.
  These intervals describe row sampling, not training variability.
- Transfer and mixtures are secondary. Transfer uses the source-selected
  checkpoint only. Mixtures use training portions only, and select by
  equal-weight mean validation macro F1 across included sources.

## Running the pilot

Use the cached base revisions in the script. Check membership and tokenizer
lengths with `.venv/bin/python experiments/check_matched_v2.py`.

    .venv/bin/python -u experiments/matched_v2.py --dataset Kaggle --model mbert --lr 2e-5 --seed 101 --pause-after-epoch
    .venv/bin/python -u experiments/matched_v2.py --dataset Kaggle --model muril --lr 2e-5 --seed 101 --pause-after-epoch

Replace --pause-after-epoch with --resume to continue. Local runs under
runs/matched_v2 store configuration, process ID, validation predictions
and scores. Checkpoints include optimizer, scheduler, trainer step, CPU
and device random states. Keep the latest and best during training. Stop
before launching another run if less than 25 GiB remain. Verify outputs
and review disk use before archiving any completed tuning checkpoints.

## Kaggle grid and storage

The tuning seeds are 101 and 202 only. The final seeds 7, 13, 42, 73 and
97 are reserved. The tuning command rejects them. To start or resume the
Kaggle grid, first check there is no active training process. Then run:

    .venv/bin/python -u experiments/kaggle_grid.py --run --compact

Without either flag the command verifies and summarizes completed runs
only. The queue skips finished runs and resumes interrupted ones from
their latest complete checkpoint. The order is 2e-5, 3e-5, 5e-5, 1e-5.
Local progress lives in runs/matched_v2/grid_status.json and each run's
process.json, training.log (queue launches), checkpoints and finished.json.
After checking each epoch against the ordered validation predictions and
the selected model replay, --compact retains the selected and final weights
and removes intermediate checkpoints and restart-only files. Finished runs
are no longer resumable. Per-row data stays local. Aggregate tables in
results/matched_v2/kaggle_tuning_{epochs,rates}.csv are provisional until
all 16 runs are verified. No learning rate is chosen from a partial grid.

## Kaggle source comparison: December 13, 2026

This is a secondary comparison added **after** inspecting Kaggle tuning
predictions and **before** final testing. The [source audit](source_audit_v2.md)
is complete. TSV-only tuning finished on December 16. Final scoring is separate.

1. Keep the original two-source Kaggle condition and its grid as the primary
   v2 result. It uses the published sources with project filtering, not the
   entire unmodified download. Do not overwrite any results or assignments.
2. Define a second condition by keeping only `source == hate_speech_tsv`
   within each retained Kaggle partition. Remove 143 training, 25 validation
   and 38 test list rows. Keep 3,171 / 684 / 673 rows, including the single
   one-word TSV training row. Do not split again or relabel. Verify and
   record membership checksums before training. Use separate run paths.
3. Start both models from the same base revisions, using the original
   four-rate grid, tuning seeds 101 and 202, schedule and tie rules. Select
   on the 684 TSV validation rows only. Record one-class epochs, first
   correct TSV positives, selected rates and the same fixed word probes.
   Compare with full-training predictions re-scored on the same 684 rows
   at each rate and epoch. This checks for a change at fixed settings.
4. After selection, use the five reserved seeds and identical test safeguards
   above. In the single final scoring pass, retain the original 711-row
   benchmark and derive its TSV slice from those same predictions. Compare
   the two training conditions **on the same 673 TSV test rows**, never
   by subtracting scores on populations of different sizes. Report paired
   macro F1 changes (TSV-only minus original) per model, the mBERT minus
   MuRIL gap under each condition, seed variation and paired row intervals.
   Refit the same TF-IDF baselines on the reduced training pool.

This measures the effect of changing the whole training and selection
procedure. Removing the list also changes class balance, training size and
updates per epoch. It does not by itself isolate a causal length mechanism.

### Reproduce TSV tuning

Use the project Python environment from the repository root. Check free
disk space and confirm no grid is active before starting training.

    .venv/bin/python experiments/check_kaggle_tsv.py
    .venv/bin/python experiments/kaggle_grid.py --dataset KaggleTSV --run --compact
    .venv/bin/python experiments/matched_v2_baselines.py --tsv-only
    .venv/bin/python experiments/probe_kaggle_words.py --tsv-only
    .venv/bin/python experiments/probe_kaggle_words.py --mbert-3e
    .venv/bin/python experiments/probe_kaggle_words.py --mbert-3e --tsv-only
    .venv/bin/python experiments/compare_kaggle_sources.py

The comparison requires the original grid and source audit. The two
additional mBERT probes at 3e-5 were added after TSV-only rate selection.

### THAR memory adjustment, December 16

The first MuRIL 2e-5 seed 101 attempt stopped after step 300, before any
validation scores, when MPS ran out of memory. Restart from the same seed.
For both THAR models, pad each batch to the next multiple of 32 tokens,
with the same 256-token cap and attention masks. Release unused MPS cache
every 50 steps. Keep batch size, data order settings and the optimizer
schedule unchanged. Apply the same padding in THAR final training. No
completed scores are discarded. Padding can affect stochastic training.

## Final training lock, December 16

The completed validation grids fixed these rates before final training.

| Condition | mBERT | MuRIL |
|---|---:|---:|
| Kaggle | 1e-5 | 3e-5 |
| CM | 5e-5 | 2e-5 |
| THAR | 1e-5 | 2e-5 |
| KaggleTSV (secondary) | 3e-5 | 3e-5 |

For each condition in the table, substitute its exact name for Kaggle:

    .venv/bin/python -u experiments/kaggle_grid.py --dataset Kaggle --final --run --compact
    .venv/bin/python experiments/kaggle_grid.py --dataset Kaggle --final

The first command runs or resumes the ten fresh fits. The second verifies
them without training. Both recalculate the rate choices from all 64
tuning epochs for that condition. Only the winning validation checkpoint
is retained after verification, along with every epoch's validation
predictions and scores. Final seeds never determine a new learning rate.
The training runner does not evaluate on test. The original benchmark and
its TSV-only comparison share rows and are not independent datasets.

## Test scoring lock, December 17

The [selection manifest](../results/matched_v2/final_selections.csv) pins
each selected step, seed, rate and SHA-256 hashes of the local weights,
tokenizer and configuration. This is a record of these fits, not a
promise that rerunning training will give byte-identical weights.

    .venv/bin/python experiments/paired_macro_f1.py
    .venv/bin/python experiments/final_evaluation.py check
    .venv/bin/python experiments/final_evaluation.py lock
    .venv/bin/python experiments/final_evaluation.py score
    .venv/bin/python experiments/final_evaluation.py report

The lock command is for the initial freeze only; it refuses to overwrite
an existing manifest. Score verifies all fits against the lock and uses
local CPU inference in evaluation mode. Refit both TF-IDF models per
condition on training only at random state 101. Run a single scoring
process. If interrupted, resume with score; it checks and reuses complete
prediction files. Once complete, use only report. Each file stays under
`runs/matched_v2/final_test`. The shared 673-row comparison subsets saved
two-source Kaggle decisions, without running those models a second time.
The reporting script reads cached predictions, not model weights. Keep
all seeds, including one-class outputs. Intervals are paired across rows
and conditional on the five fits. No correction for multiple comparisons.

## Secondary THAR script probe

After matched test scoring, freeze a paired text perturbation. Use all
327 Devanagari-only and 1,331 Latin-only rows, exclude 72 mixed rows.
Convert each word to the other script, including English words in the
Latin input; keep digits and punctuation. No label or prediction filters.
Use the Hindi prefix, greedy decoding, decoder positions starting at 2
and the [ONNX conversion](https://huggingface.co/wasi-master/indicxlit-onnx)
of [AI4Bharat IndicXlit](https://github.com/AI4Bharat/IndicXlit).
The revision is pinned in experiments/thar_script_probe.py. Use ONNX
Runtime 1.23.2 with the snapshot cached, run the script without arguments
to inspect eight synthetic examples per direction, then with --run.
Compare mean macro F1 to cached originals on the same rows using the same
five checkpoints per model. Report paired row intervals, prediction flips,
word conversion coverage and input truncation. All rows, including words
that fail conversion, remain in the comparison. This is a sensitivity
check, not a human-verified translation or a causal test of script alone.
