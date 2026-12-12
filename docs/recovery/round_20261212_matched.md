# 2026-12-12: matched retraining

Start: proposed manifest from split_audit_v1 present; 171 GiB available
and MPS accessible outside sandbox. Plan: review 94 clusters, verify and
lock membership, commit the protocol, run a validation-only pilot. No
test evaluation or changes to the exploratory manuscript.

Preflight passed for all three partitions per source and all development
token length groups. docs/matched_v2_protocol.md fixes the exclusions,
parameters and scoring policy. Use its two pilot commands, then --resume
instead of --pause-after-epoch. No model runs yet.

Milestone: protocol 1659b8d pushed before training. Kaggle mBERT seed 101,
2e-5 started on MPS (PID 96671). Check runs/matched_v2/*/process.json and
checkpoint-*/complete before resuming; never assume the PID is still live.

Milestone: Kaggle mBERT paused at step 208/832. Validation macro F1
0.656929, 117 TP, 49 FP; replayed from the prediction file. Six baseline
scores reproduced on validation. MuRIL started (PID 97505), same settings.

End: both processes exited successfully at the planned epoch-one pause.
MuRIL validation macro F1 0.378615, all negative. Both histories and
predictions are under runs/matched_v2/Kaggle_{mbert,muril}_lr2e-05_seed101/.
Each checkpoint-208 has its complete marker, weights, trainer step, optimizer,
scheduler, CPU and MPS RNG files. experiments/verify_matched_pilot.py checked
the saved state and reproduced all eight validation rows before rotation.
An actual restart is still to be tested. Total pilot storage about 9.3 GiB,
162 GiB free. Budget for archiving after completed tuning runs, not during.
experiments/paired_macro_f1.py passed synthetic checks only. Full final
training and test orchestration remain pending. No running jobs.

Next from the repository root, run sequentially on MPS:

    .venv/bin/python -u experiments/matched_v2.py --dataset Kaggle --model mbert --lr 2e-5 --seed 101 --resume
    .venv/bin/python -u experiments/matched_v2.py --dataset Kaggle --model muril --lr 2e-5 --seed 101 --resume
