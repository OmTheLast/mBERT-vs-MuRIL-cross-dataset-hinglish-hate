# 2026-12-12: Kaggle matched v2 continuation

Start: checkpoint 208/832 present for both models, 161 GiB available.
Continue epochs 2-4 with seed 101, 2e-5, the original four-epoch schedule,
validation only. Track positive predictions, true positives and false alarms.
Use the latest complete checkpoint after any interruption. Check process.json
under each runs/matched_v2/Kaggle_*_lr2e-05_seed101 folder and verify the PID
is not active before resuming. Commands from the project root:

    .venv/bin/python -u experiments/matched_v2.py --dataset Kaggle --model muril --lr 2e-5 --seed 101 --resume
    .venv/bin/python -u experiments/matched_v2.py --dataset Kaggle --model mbert --lr 2e-5 --seed 101 --resume

MuRIL PID 3764 resumed from step 208 on MPS and saved checkpoint-300.
New per-epoch files validation_step_{step}.csv stay in the local run directory.

MuRIL epoch 2 (416): 39 TP, 2 FP, 238 FN, 430 TN; macro F1 0.513551.
One-class output ended on validation. Continue without changing settings.

MuRIL epoch 3 (624): 101 TP, 36 FP, 176 FN, 396 TN; macro F1 0.638384.
All 39 earlier TP were retained, 62 gained. Step 624 saved; epoch 4 running.

MuRIL exited successfully at step 832; epoch 4 selected, 100 TP and 31 FP.
Verified all four histories from validation files and checked selected replay.
mBERT PID 4172 resumed on MPS from step 208. No test scoring.

mBERT epoch 2 (416): 98 TP, 19 FP, 179 FN, 413 TN; macro F1 0.652051.

mBERT epoch 3 (624): 122 TP, 66 FP, 155 FN, 366 TN; macro F1 0.646416.
Checkpoint 624 saved, epoch 4 running.

End: mBERT finished at step 832, 156 TP and 112 FP in epoch 4.
Selected mBERT step 208 and MuRIL step 832. Both processes exited normally;
finished.json present in both directories. No running jobs. Run directories
use 4.0 and 5.3 GiB respectively. experiments/verify_matched_pilot.py
recomputed all eight validation rows and six baselines, checked selected
predictions byte for byte and checked step/optimizer/scheduler state.
Public tables: results/matched_v2/kaggle_lr2e-05_seed101_validation.csv
and kaggle_lr2e-05_seed101_selected_overlap.csv. No test scores.
Next planned comparison: same Kaggle pair at 2e-5, tuning seed 202;
check disk and retention first. No further runs launched.
