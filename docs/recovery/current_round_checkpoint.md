# Current Recovery Checkpoint

2026-12-13: source diagnostics verified; see round_20261213_source_audit.md
and ../source_audit_v2.md. Read-only inputs, no training or test scoring.
No active audit jobs. Next proposed action: derive and checksum TSV-only
membership and verify separate run paths under ../matched_v2_protocol.md.
The original Kaggle grid remains complete. No TSV-only runs yet.

2026-12-12: Kaggle matched v2 grid completed and verified. No active jobs.
See round_20261212_kaggle_grid.md. Do not resume completed jobs.
Kaggle only: mBERT 1e-5, MuRIL 3e-5. No final seeds or test scores used.
Next proposed step: prepare the validation-only CM tuning grid.

## Earlier milestones

2026-12-12: Kaggle seed 101 at 2e-5 finished and verified for both models.
See round_20261212_kaggle_resume.md. Do not resume these completed runs.
No active jobs. Next proposed step: check storage then repeat at seed 202.

## Earlier checkpoints

2026-12-12: Kaggle continuation starting. See round_20261212_kaggle_resume.md
for commands and status. Both complete checkpoints at step 208.

2026-12-12: matched v2 splits frozen; all six validation baselines and the
Kaggle pair at epoch 1/4 verified. No active jobs. No final-test scoring.
Next: use the two --resume commands in round_20261212_matched.md to continue
from step 208. Confirm step progression and storage before expanding tuning.

2026-12-01: split audit completed and reproduced. See
round_20261201_split_audit.md and ../split_audit_v1.md for artifact paths,
counts and checks. No training or pending jobs. Next: decide the treatment
of 94 candidate clusters before locking split assignments.

Latest round, 2026-11-16: paper-folder compilation repaired and verified.
See round_20261116_editor_compile.md. No running jobs or remaining compile
blockers. Next user action if the preview is stale: click Compile PDF.

## Previous paper preparation round

Date: 2026-11-16
Status: completed and verified locally

Request: prepare the research paper in LaTeX and remove the v0.5 manuscript.

Authoritative artifact: paper/main.tex, edited in the existing document tab.
Removed superseded paper/application_research_draft.md and its generated PDF;
earlier versions remain in Git history. Historical Overleaf entry point now
includes main.tex. Current paper uses inline citations and four saved figures.

Verified: desktop editor compiler returned success; paper/build_manuscript.py
matched 31 result rows to saved CSVs, resolved citations/cross-references and
found all figure assets. Old build commands no longer overwrite paper sources.

Git integration: fetched newer origin/main changes through 992a8c1 and merged
them, retaining upstream README styling, portfolio links, chart/script and logs.
Updated paper links in both README files; no remote work was discarded.

Research boundaries: matched evaluation data still selects epochs; transfer,
mixed and threshold results are exploratory single-seed evidence. No new
training, annotations or result metrics were created. No separate PDF export.

Round details: round_20261116_latex_paper_start.md and
round_20261116_latex_paper_end.md. No running jobs or blockers.

Exact next action: verify Git publication against origin/main after the paper
commit. Future research priority remains independent final evaluation and
human-reviewed error examples; no new training is authorized by this log.
