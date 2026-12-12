# Kaggle learning-rate grid, 2026-12-12

Start: two completed 2e-5 runs at tuning seed 101; 161 GiB free.
Verify the saved predictions and histories before retaining selected
weights and removing redundant checkpoint data. Next: 2e-5 seed 202,
then 3e-5, 5e-5 and 1e-5, both tuning seeds and models. Same Kaggle
split and settings. No reserved final seeds or test scoring.

Verified pilot history and predictions before and after cleanup. Retained
selected and last weights plus all metrics and predictions; released about
7.1 GiB of redundant checkpoint data. MuRIL 2e-5 tuning seed 202 started
on MPS, PID 5606. If interrupted, verify the process is gone and run:

    .venv/bin/python -u experiments/matched_v2.py --dataset Kaggle --model muril --lr 2e-5 --seed 202 --resume

Then run the remaining queue with the command in matched_v2_protocol.md.

MuRIL seed 202 at 2e-5: epoch 1 all negative; epoch 2 had 98 TP and
28 FP, validation macro F1 0.641206. Checkpoint 416 complete.

MuRIL 202 verified and compacted: best epoch 4, macro F1 0.656435.
Grid PID 6123 began with mBERT 202 at 2e-5 (PID 6131). Local rolling
checkpoint: runs/matched_v2/grid_status.json and individual process.json,
training.log, validation_step_*.csv and checkpoint-*/complete. Check PIDs
before restarting. The remaining queue resumes sequentially with:

    .venv/bin/python -u experiments/kaggle_grid.py --run --compact

Milestone: 2e-5 both seeds verified (4/16). mBERT seed 202 selected
epoch 4, 0.6707 macro F1 (rounded). Next group: 3e-5, then 5e-5, 1e-5.
Aggregate outputs: results/matched_v2/kaggle_tuning_epochs.csv and
kaggle_tuning_rates.csv. Track verified count in grid_status.json.

Milestone: 3e-5 both seeds verified and compacted (8/16). The grid
advanced to MuRIL 5e-5 seed 101. No test scoring or final seeds.

Milestone: 5e-5 both seeds verified (12/16), selected and last weights
retained. Aggregate tables saved. Remaining: 1e-5 both seeds and models.
