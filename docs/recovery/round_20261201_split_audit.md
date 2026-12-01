# 2026-12-01: proposed split audit

Start: read the current checkpoint; found all three processed sources, native
CM split column and both cached base tokenizer snapshots. Clean starting tree.
Request: audit leakage, propose fixed assignments and measure token truncation.
No training, evaluation scores, raw-text uploads or manuscript changes.
Next: build local row manifest and publish aggregate counts and checksums;
verify isolation, deterministic regeneration and development-only token counts.

End: completed and verified. scripts/audit_proposed_splits.py produced the
manifest and tables documented in docs/split_audit_v1.md. A matplotlib import
initially failed due to a local expat linkage error; deferred plotting import
in analyze_datasets.py so this text-only audit does not load matplotlib.
Both independent runs finished and files matched byte for byte. No jobs left.
Next: review or explicitly retain quarantine for 94 candidate clusters before
locking the split protocol; no final-test scores produced.
