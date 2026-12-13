# 2026-12-13: source and length diagnostics

Start: verify source and single-word counts on frozen partitions; re-score
64 Kaggle validation epochs and probe retained MuRIL checkpoints. No
training, test inference or changes to original inputs. 5e-5 first-epoch
predictions exist but first-epoch weights were rotated out. Record any
alternative probes separately. Next: run the source audit and check the
derived tables before recording the follow-up protocol.

Milestone: experiments/source_audit.py reproduced 64 full validation
confusion matrices and wrote results/source_audit_v2/. MuRIL 9 to 14
all-negative epochs, mBERT 0 to 0; selected rates unchanged. Next: probe
retained checkpoints with matched words, verify controls and record counts.

Completed and verified: experiments/probe_kaggle_words.py ran on CPU on
eight retained models (session 27772 exited successfully). All isolated
controls flagged, none in the Hinglish frame. Repetitions often flagged.
Token IDs matched the base tokenizers on all probe strings despite a
loader warning. Unpadded decisions and saved list predictions matched.
Only later 5e-5 checkpoints were available for probing.

Verified all 64 full results, subset confusion counts, grid choices, 192
score rows, 2,080 probe decisions aggregated into 96 rows, report probe
table and local links. Commands and limitations: ../source_audit_v2.md.
Aggregate files: results/source_audit_v2/. Local row-level probes:
runs/matched_v2/source_audit_v2/. Updated ../research_journal.md and
../matched_v2_protocol.md. No active audit jobs, training or test scores.

Next proposed action: derive and checksum TSV-only row IDs from frozen
assignments, test source filtering and separate output paths, and verify
disk space before launching any additional training. Do not resume the
completed two-source grid. The TSV-only experiment has not started.
