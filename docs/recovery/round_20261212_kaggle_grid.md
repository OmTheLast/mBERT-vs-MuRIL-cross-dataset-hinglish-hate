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
