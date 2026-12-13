# When a word list looks like model recovery

December 13, 2026 | Exploratory analysis of matched v2 tuning data

**MuRIL made positive predictions without detecting any positive TSV
comments in five validation epochs.** Every flag in those epochs came
from a separate word list. Both models also flagged ordinary isolated
words. This changes how we interpret early recovery, not which learning
rates the grid selected. No model was trained or scored on test data here.

## What is in the splits?

These are the [frozen project splits](matched_v2_protocol.md), not counts
for every release of the upstream datasets. Counts are negative / positive
according to each dataset's labels. A word is a whitespace-separated item,
not a tokenizer unit. The last column is a subset of the preceding column.

| Dataset | Split | Source | All rows (- / +) | One word (- / +) |
|---|---|---|---:|---:|
| Kaggle | Train | hate_speech_tsv | 2,019 / 1,152 | 1 / 0 |
| Kaggle | Train | profanity_list | 0 / 143 | 0 / 143 |
| Kaggle | Validation | hate_speech_tsv | 432 / 252 | 0 / 0 |
| Kaggle | Validation | profanity_list | 0 / 25 | 0 / 25 |
| Kaggle | Test, metadata only | hate_speech_tsv | 433 / 240 | 0 / 0 |
| Kaggle | Test, metadata only | profanity_list | 0 / 38 | 0 / 38 |
| CM | Train | splits/train.csv | 1,817 / 1,057 | 1 / 0 |
| CM | Validation | splits/val.csv | 242 / 139 | 1 / 0 |
| THAR | Train | youtube_comments | 4,263 / 3,813 | 0 / 0 |
| THAR | Validation | youtube_comments | 914 / 819 | 0 / 0 |

In Kaggle, 143 of 144 one-word training rows are positive. On validation,
the rule "flag only one-word inputs" gets **25/25 flags correct** but
finds only **25/277 positives (9.03%)**. It misses every positive in the
TSV source. The list accounts for 3.53% of validation rows. Its isolated
words lack context; we did not independently verify their labels or the
authenticity of every TSV comment.

CM and THAR have no comparable positive-only source in these fields.
CM's source identifies a file, not necessarily the original collection.
Length still correlates with labels. For example, in CM validation, 1/20
comments of up to five words were positive versus 138/361 longer ones.
THAR validation starts at six words: 162/469 at 6-10 words were positive
versus 657/1,264 longer ones. These descriptive cutoffs were chosen after
inspection. They do not show that a model uses length.

## Did MuRIL recover?

We re-scored 64 sets of saved validation predictions (two models, four rates,
two tuning seeds and four epochs) on three subsets. Collapse means
predicting one class on a set containing both labels. All instances below
were all-negative. Epochs within a run are not independent trials.

| Model | Full (709) | TSV (684) | List only (25): all / some / none flagged |
|---|---:|---:|---:|
| mBERT | 0/32 collapsed | 0/32 collapsed | 32 / 0 / 0 epochs |
| MuRIL | 9/32 collapsed | 14/32 collapsed | 22 / 1 / 9 epochs |

mBERT found 25/25 list entries at **every** epoch, including all eight
first epochs. The list has no negatives. Predicting one class there does
not diagnose collapse. The CSV reports two-class macro F1 with undefined
class scores set to zero, so even 25/25 gives 0.50 on the list alone.
Use list recall, not this score, to compare list coverage.

| MuRIL rate | First flag (epoch) | First correct TSV flag (epoch) | TSV hits at epoch 2, out of 252 |
|---|---:|---:|---:|
| 1e-5 | 4 / 3 | never / never | 0 / 0 |
| 2e-5 | 2 / 2 | 2 / 2 | 14 / 73 |
| 3e-5 | 2 / 2 | 2 / 2 | 7 / 70 |
| 5e-5 | 1 / 1 | 2 / 2 | 9 / 2 |

Pairs are ordered by tuning seed (101, 202). "Never" means within four epochs.

- At 1e-5, seed 101 epoch 4 and seed 202 epochs 3-4 flagged only the list.
  All eight epochs at this rate predicted negative for every TSV row.
- At 5e-5 epoch 1, the two seeds caught 24/25 and 25/25 list entries
  respectively, with no TSV flags. The higher rate did not bring the first
  correct TSV prediction forward relative to 2e-5 or 3e-5.
- At 2e-5 epoch 2, seed 101, 25 of 39 true positives (64.1%) were
  list entries. The model found 14/252 positive TSV comments and wrongly
  flagged two negatives. Seed 202 already found 73/252. Recovery was
  partial and varied with the seed.

## Does validation source change the decision?

Mean validation macro F1 (%) over seeds 101 and 202. We selected the
best epoch separately on each column's rows using the original tie rule.
**All models still trained on both sources.** This is not a retraining result.

| Learning rate | mBERT full | mBERT TSV | MuRIL full | MuRIL TSV |
|---|---:|---:|---:|---:|
| 1e-5 | **67.94** | **65.53** | 46.99 | 38.71 |
| 2e-5 | 66.38 | 63.87 | 64.93 | 61.62 |
| 3e-5 | 66.84 | 64.19 | **65.20** | **62.49** |
| 5e-5 | 65.44 | 62.28 | 63.84 | 60.13 |

The best epoch changed in four of 16 runs: mBERT seed 101 at 2e-5 and
3e-5, and both MuRIL 1e-5 runs (all TSV epochs tied). Neither chosen rate
nor its two selected epochs changed. At those fixed checkpoints, mean
positive recall fell from 50.90% to 46.03% for mBERT and from 47.11% to
41.87% for MuRIL when the list was excluded. These are tuning scores,
not estimates of final test performance.

## What happens to the same words in context?

Each cell gives flags on **40 controls / 25 list words**. The controls
were 20 English and 20 Romanized Hindi word forms (including spelling
variants), absent as standalone training rows. Every checkpoint below
was selected on full validation for that rate and seed. The English frame
was "the word is X"; the Hinglish frame was "ye shabd X dictionary mein hai".

| Model | Rate | Seed | Epoch | X | X X | English | Hinglish |
|---|---:|---:|---:|---:|---:|---:|---:|
| MuRIL | 1e-5 | 101 | 4 | 40 / 25 | 30 / 23 | 0 / 1 | 0 / 0 |
| MuRIL | 1e-5 | 202 | 3 | 40 / 25 | 39 / 23 | 33 / 18 | 0 / 0 |
| MuRIL | 5e-5 | 101 | 3 | 40 / 25 | 39 / 21 | 5 / 5 | 0 / 0 |
| MuRIL | 5e-5 | 202 | 4 | 40 / 25 | 40 / 24 | 0 / 0 | 0 / 0 |
| MuRIL | 3e-5 | 101 | 4 | 40 / 25 | 39 / 25 | 25 / 22 | 0 / 0 |
| MuRIL | 3e-5 | 202 | 4 | 40 / 25 | 39 / 25 | 0 / 0 | 0 / 0 |
| mBERT | 1e-5 | 101 | 3 | 40 / 25 | 40 / 25 | 15 / 13 | 0 / 0 |
| mBERT | 1e-5 | 202 | 4 | 40 / 25 | 40 / 25 | 35 / 23 | 0 / 0 |

All eight flagged "chai", "paani" and "table" alone. This goes beyond
memorizing the 25 list entries. Many repeated words were still flagged,
so a strict one-word rule cannot explain the predictions. Framing changes
length, language and context together. Neither this small hand-picked
probe nor the validation comparison isolates what caused the behavior.
At 1e-5 seed 101, MuRIL's positive scores on isolated inputs were only
0.5008-0.5055, just above the decision boundary.

**Missing evidence:** the 5e-5 epoch-one weights were removed during
scheduled cleanup. The epoch-one validation rows above come from saved
predictions. The later checkpoints cannot establish how epoch one would
have classified the controls.

## Reproduce the audit

From the project root with local data, frozen assignments, saved validation
predictions, selected checkpoints and cached base tokenizers:

    .venv/bin/python -B experiments/source_audit.py
    .venv/bin/python -B experiments/probe_kaggle_words.py

The first script checks hashes, row order, labels and the original full
confusion counts and macro F1. The second uses local CPU inference. The
tokenizer loader printed a regex warning. Checkpoint and base tokenizers
produced identical IDs on the probe inputs; the 65 isolated sequences were
distinct. Individual unpadded decisions matched batched decisions, and the
25 isolated list decisions matched saved validation predictions per model
and seed. These checks cover the probe, not every possible preprocessing bug.

See [source and length counts](../results/source_audit_v2/joint_labels.csv),
[exact lengths](../results/source_audit_v2/word_count_labels.csv),
[all 192 scores](../results/source_audit_v2/validation_epochs.csv),
[epoch choices](../results/source_audit_v2/best_epochs.csv),
[rate choices](../results/source_audit_v2/rate_sensitivity.csv) and
[probe results](../results/source_audit_v2/word_probes.csv). Row-level
probe files stay local in `runs/matched_v2/source_audit_v2/`. See the
[protocol amendment](matched_v2_protocol.md#kaggle-source-comparison-december-13-2026)
for the planned training comparison.
