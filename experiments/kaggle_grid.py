"""Run one frozen tuning grid. Test and final seeds are out of scope."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

from matched_v2 import CONDITIONS, RUNS, ROOT, RATES, SEEDS, save_json
from verify_matched_pilot import verify_run


OUT = ROOT / "results/matched_v2"
GRID = [(model, rate, seed) for rate in (2e-5, 3e-5, 5e-5, 1e-5)
        for seed in SEEDS for model in ("muril", "mbert")]


def folder(model, rate, seed, dataset):
    return RUNS / f"{dataset}_{model}_lr{rate:g}_seed{seed}"


def compact(run, step, last):
    """Keep selected and final weights. Never touch an unfinished run."""
    if not (run / "finished.json").is_file() or run.is_symlink() or run.parent != RUNS:
        raise ValueError(f"Unsafe run path: {run}")
    keep = {f"checkpoint-{step}", f"checkpoint-{last}"}
    for name in keep:
        path = run / name
        if path.is_symlink() or not (path / "model.safetensors").is_file():
            raise ValueError("Missing retained weights")
    # Write the verified retention decision before cleanup so it can be retried.
    save_json(run / "retention.json", dict(seed_role="tuning", best_step=step,
                                           retained=sorted(keep), resumable=False))
    for path in run.glob("checkpoint-*"):
        if path.is_symlink() or not path.name.removeprefix("checkpoint-").isdigit():
            raise ValueError(f"Unexpected checkpoint: {path}")
        if path.name in keep:
            for file in ("complete", "optimizer.pt", "scheduler.pt", "mps_rng.pt", "rng_state.pth"):
                (path / file).unlink(missing_ok=True)
        elif (path / "complete").is_file():
            shutil.rmtree(path)


def verify(job, cleanup):
    if not __debug__:
        raise RuntimeError("Verification requires enabled assertions")
    run = folder(*job)
    if not (run / "finished.json").exists():
        raise ValueError("Unfinished run")
    rows = list(verify_run(*job))
    if len(rows) != 4:
        raise ValueError("Four verified validation epochs required")
    for row in rows:
        row["seed_role"] = "tuning"
    save_json(run / "verified_validation.json", rows)
    if cleanup:
        done = json.loads((run / "finished.json").read_text())
        compact(run, done["best_step"], done["history"][-1]["step"])
    return rows


def report(rows):
    table = pd.DataFrame(rows)
    if table.empty:
        return
    OUT.mkdir(exist_ok=True, parents=True)
    best = table.loc[table.selected]
    summary = best.groupby(["model", "learning_rate"]).agg(
        seeds=("seed", "nunique"), mean_macro_f1=("f1_macro", "mean"),
        sd_macro_f1=("f1_macro", "std"), mean_positive_recall=("recall_positive", "mean"),
        selected_collapses=("collapse", "sum")).reset_index()
    summary["chosen_rate"] = False
    if len(best) == len(GRID) and summary.seeds.eq(len(SEEDS)).all():
        # Grouping sorts rates ascending, so idxmax resolves exact ties to lower rates.
        summary.loc[summary.groupby("model").mean_macro_f1.idxmax(), "chosen_rate"] = True
    for frame, name in ((table, "epochs"), (summary, "rates")):
        path = OUT / f"{table.dataset.iloc[0].lower()}_tuning_{name}.csv"
        temp = path.with_suffix(".tmp")
        frame.to_csv(temp, index=False)
        temp.replace(path)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CONDITIONS, default="Kaggle")
    parser.add_argument("--run", action="store_true", help="Train missing jobs and resume interrupted jobs")
    parser.add_argument("--compact", action="store_true", help="Release restart files after verification")
    args = parser.parse_args()
    if set(RATES) != {job[1] for job in GRID}:
        raise ValueError("Protocol rates changed")
    rows = []
    pending = []
    status_file = RUNS / ("grid_status.json" if args.dataset == "Kaggle"
                          else f"{args.dataset}_grid_status.json")
    for params in GRID:
        job = (*params, args.dataset)
        if (folder(*job) / "finished.json").is_file():
            rows.extend(verify(job, args.compact))
        else:
            pending.append(job)
    report(rows)
    if not args.run:
        return
    for job in pending:
        model, rate, seed, dataset = job
        run = folder(*job)
        run.mkdir(exist_ok=True, parents=True)
        cmd = [sys.executable, "-u", str(Path(__file__).with_name("matched_v2.py")),
               "--dataset", dataset, "--model", model, "--lr", str(rate), "--seed", str(seed),
               "--resume"]
        status = dict(job=run.name, grid_pid=os.getpid(), verified=len(rows)//4, command=cmd)
        save_json(status_file, dict(status, state="launching"))
        with (run / "training.log").open("a") as log, subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            save_json(status_file, dict(status, state="running", pid=proc.pid))
            print("Running", run.name, proc.pid, flush=True)
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith(("{'eval_loss'", "Recovery checkpoint", "Resuming from")):
                    print(line.strip(), flush=True)
            if proc.wait():
                save_json(status_file, dict(status, state="failed"))
                raise RuntimeError(f"Check {run.name}/training.log")
        rows.extend(verify(job, args.compact))
        report(rows)
        save_json(status_file, dict(status, state="verified", verified=len(rows)//4))


if __name__ == "__main__":
    main()
