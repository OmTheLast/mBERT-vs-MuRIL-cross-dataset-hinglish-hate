# Split audit: proposed follow-up, December 1, 2026

**Decision pending:** review 94 groups of similar but non-identical comments
before locking these splits. This is data preparation, not new model evidence.
No classifier, checkpoint selection, predictions or test scores were used.

| Dataset (positive label) | Input | Set aside for review | Other exclusions | Proposed train | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|
| [Kaggle, Dhekane](https://www.kaggle.com/datasets/sharduldhekane/code-mixed-hinglish-hate-speech-detection-dataset) (hate) | 4,780 | 46 | 0 | 3,314 | 709 | 711 |
| [CM source splits](https://github.com/shikharras/cm-hate-speech-detection) (offensive) | 3,900 | 201 | 41 | 2,874 | 381 | 403 |
| [THAR](https://github.com/aakash-dl/THAR) ([Sharma et al.](https://doi.org/10.1145/3653017); AntiReligion) | 11,549 | 10 | 0 | 8,076 | 1,733 | 1,730 |

## How rows were assigned

The input is the exact processed CSV identified by its SHA-256 checksum.
Row numbers are zero-based data-record positions, not physical file lines.
Original text is unchanged. For matching only, we normalize Unicode to NFC,
case-fold, strip URLs and mentions, replace Unicode punctuation with spaces,
and collapse whitespace. We group identical keys, then connect distinct keys
with at least 90% Jaccard similarity between sets of five-character substrings
(shared substrings divided by all distinct substrings). Connected groups may
contain indirect matches. Short keys under five characters get exact-key
matching only. These rules do not detect paraphrases or all transliterations.

Across the three sources, **no text groups linked two datasets under these
rules**. Within sources we set aside every group containing non-identical
originals: 21 groups on Kaggle, 68 on CM, five on THAR. They are candidates,
not confirmed duplicates; excluding them may change which comments are
represented. Review them locally before finalizing exclusions.

CM had 125 rows with an exact repeated text; 31 had a text with conflicting
labels. Of these 31, 24 were already in the non-identical review queue; seven
were excluded solely for conflicting labels. Another 34 redundant copies
were excluded, retaining one original for agreeing exact-only groups, in
priority order test, validation, train. No CM row moved between splits.
136 CM rows belonged to clusters spanning native splits (includes candidates,
not 136 proven leaks). CM's processed tweet IDs are not reliable unique keys:
491 ID values map to multiple distinct texts.

For Kaggle and THAR, we sorted retained groups by a salted SHA-256 of their
group ID within each label and script stratum, with rounded boundaries at
70% and 85%. Membership does not vary with the training seed. Script is a
character-range bucket on original text, not a language annotation.

## What the token limit hides

Counts below are training plus validation only. We tokenized the original
comments with each pinned base tokenizer, including special tokens, with no
padding or truncation, and counted lengths strictly above each limit.

| Dataset | Dev rows | mBERT >128 | MuRIL >128 | mBERT >256 | MuRIL >256 |
|---|---:|---:|---:|---:|---:|
| Kaggle | 4,023 | 7 (0.17%) | 1 (0.02%) | 0 | 0 |
| CM | 3,255 | 12 (0.37%) | 6 (0.18%) | 0 | 0 |
| THAR | 9,809 | 485 (4.94%) | 303 (3.09%) | 133 (1.36%) | 74 (0.75%) |

THAR mixed-script rows show the largest rates: 67/408 (16.4%) for mBERT
and 43/408 (10.5%) for MuRIL at 128 tokens. At 256 these become 33/408
and 16/408. This measures text lost, not whether it contained harmful content
or caused an earlier model error. Consider a common 256-token limit after a
memory check, before selecting settings. The final protocol is not locked.

## Reproduction and next decision

From the repository root with the processed inputs and the two tokenizer
revisions cached locally, run `.venv/bin/python scripts/audit_proposed_splits.py`.
The script prints counts, saves the local manifest under
`data/processed/split_audit_v1/proposed_assignments.csv`, and writes
[checksums and aggregate tables](../results/split_audit_v1/). The manifest's
status and cluster columns locate review candidates without publishing text.
It is a proposal, not a new training input yet.

Verified: two runs with different hash-seed environments gave byte-identical
manifests and public tables. Retained groups are unique, retained CM rows
keep their native splits, and all nine partitions contain both labels. A
synthetic brute-force comparison agreed on all 403 qualifying pairs across
438 strings. Re-splitting previously explored collections does not make them
independent new data. Next: resolve or explicitly keep the candidate groups
excluded, sign off the manifest and evaluation protocol, then wire separate
validation-only training and final-test evaluation. Earlier results stand.
