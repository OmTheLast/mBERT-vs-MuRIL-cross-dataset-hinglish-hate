"""Recompute validation scores and check restart state for the first Kaggle pair."""
import json
import math

import pandas as pd
import torch
from safetensors import safe_open

from matched_v2 import (MANIFEST, ROOT, RUNS, SEEDS, RATES, REVISIONS, development,
                        FINAL_RATES, FINAL_SEEDS)
from run_cross_dataset_baselines import compute_metrics


def verify_predictions(path, dataset):
    _, expected = development(dataset)
    df = pd.read_csv(path)
    if not df[["row", "label"]].equals(expected[["row", "label"]]) or not df.pred.isin([0, 1]).all():
        raise ValueError(f"Invalid validation predictions: {path.name}")
    return compute_metrics(df.label, df.pred)


def verify_checkpoint(path, epoch, best_step, steps, archived=False):
    state = json.loads((path / "trainer_state.json").read_text())
    assert archived or (path / "complete").is_file()
    assert state["global_step"] == steps * epoch and state["max_steps"] == steps * 4
    assert state["epoch"] == epoch and state["best_global_step"] == best_step
    with safe_open(path / "model.safetensors", framework="pt") as tensors:
        assert tensors.get_tensor("classifier.weight").size(0) == 2
    if archived:
        return state["best_metric"]
    for name in ("optimizer.pt", "scheduler.pt", "mps_rng.pt"):
        saved = torch.load(path / name, map_location="cpu", weights_only=True)
        if name == "scheduler.pt":
            assert saved["last_epoch"] == state["global_step"]
        elif name == "optimizer.pt":
            assert len(saved["state"]) > 0
        else:
            assert saved.numel() > 0
    assert (path / "rng_state.pth").stat().st_size > 0
    return state["best_metric"]


def verify_run(name, lr=2e-5, seed=101, dataset="Kaggle"):
    run = RUNS / f"{dataset}_{name}_lr{lr:g}_seed{seed}"
    config = json.loads((run / "config.json").read_text())
    assert config["manifest"] == MANIFEST and config["model"] == name
    assert config["dataset"] == dataset and config["seed"] == seed and config["lr"] == lr
    train, val = development(dataset)
    assert (len(train), len(val)) == (config["train_rows"], config["validation_rows"])
    assert config["batch_size"] == 16 and config["epochs"] == 4
    steps = math.ceil(len(train) / config["batch_size"])
    assert lr in RATES and config["revision"] == REVISIONS[name]
    if seed in FINAL_SEEDS:
        assert lr == FINAL_RATES[dataset][name] and config["seed_role"] == "final"
        assert config.get("pad_to_multiple_of") == (32 if dataset == "THAR" else None)
        assert (config["max_length"], config["warmup_ratio"], config["weight_decay"]) == (256, .1, .01)
    else:
        assert seed in SEEDS
        assert config.get("seed_role") == "tuning" or (seed == 101 and lr == 2e-5)
    pilot_path = run / "paused_1.json"
    pilot = json.loads(pilot_path.read_text()) if pilot_path.exists() else None
    finished = run / "finished.json"
    summary = json.loads(finished.read_text()) if finished.exists() else pilot
    history = summary["history"]
    epochs = 4 if finished.exists() else 1
    assert len(history) == epochs and (pilot is None or history[0] == pilot["history"][0])
    best = max(history, key=lambda entry: entry["eval_f1_macro"])
    step = best["step"]
    assert step == summary["best_step"]
    archived = (run / "retention.json").is_file()
    chosen_path = run / f"checkpoint-{step}"
    assert archived or (chosen_path / "complete").is_file()
    with safe_open(chosen_path / "model.safetensors", framework="pt") as tensors:
        assert tensors.get_tensor("classifier.weight").size(0) == 2
    if archived and seed in FINAL_SEEDS:
        score = verify_checkpoint(chosen_path, step // steps, step, steps, True)
    else:
        score = verify_checkpoint(run / f"checkpoint-{steps * epochs}", epochs, step, steps, archived)
    assert math.isclose(score, summary["best_validation_f1"])
    selected = run / f"selected_validation_after_{epochs}.csv"
    previous = None
    for epoch, saved in enumerate(history, 1):
        assert saved["epoch"] == epoch and saved["step"] == epoch * steps
        path = run / ("selected_validation_after_1.csv" if epoch == 1 and pilot
                      else f"validation_step_{saved['step']}.csv")
        metrics = verify_predictions(path, dataset)
        for metric in ("accuracy", "precision_positive", "recall_positive", "f1_positive",
                       "precision_macro", "recall_macro", "f1_macro"):
            assert math.isclose(metrics[metric], saved["eval_" + metric.replace("positive", "hate")])
        count = metrics["tp"] + metrics["fp"]
        assert count == saved["eval_positive_count"]
        assert saved["eval_collapse"] == int(count in (0, config["validation_rows"]))
        chosen = saved["step"] == step
        if chosen:
            assert selected.read_bytes() == path.read_bytes()
            assert math.isclose(score, metrics["f1_macro"])
        current = pd.read_csv(path)
        changes = {}
        if previous is not None:
            # Both files were checked against the same frozen validation order.
            for label, category in ((1, "tp"), (0, "fp")):
                rows = current.label == label
                changes[f"added_{category}"] = int((rows & (current.pred > previous.pred)).sum())
                changes[f"lost_{category}"] = int((rows & (current.pred < previous.pred)).sum())
        previous = current
        yield dict(dataset=dataset, model=name, seed=seed, learning_rate=lr,
                   epoch=epoch, validation_rows=config["validation_rows"],
                   collapse=saved["eval_collapse"], **metrics, selected=chosen, **changes)


def main():
    out = ROOT / "results/matched_v2"
    baselines = pd.read_csv(out / "baseline_validation.csv")
    assert len(baselines) == 6
    for row in baselines.itertuples():
        metrics = verify_predictions(RUNS / "baselines" / f"{row.dataset}_{row.model}_validation.csv", row.dataset)
        for key, value in metrics.items():
            assert math.isclose(value, getattr(row, key))
    print("All six baseline validation scores reproduced.")
    scores = [row for name in ("mbert", "muril") for row in verify_run(name)]
    table = pd.DataFrame(scores)
    print(table.to_string(index=False))
    if len(table) == 8:
        table.to_csv(out / "kaggle_lr2e-05_seed101_validation.csv", index=False)
        # verify_run has already checked each selected file against the same ordered rows.
        paired = pd.DataFrame()
        for model in ("mbert", "muril"):
            path = RUNS / f"Kaggle_{model}_lr2e-05_seed101" / "selected_validation_after_4.csv"
            decisions = pd.read_csv(path)
            paired["label"] = decisions.label
            paired[model] = decisions.pred
        counts = paired.value_counts(sort=False).rename("rows").reset_index()
        counts.to_csv(out / "kaggle_lr2e-05_seed101_selected_overlap.csv", index=False)
        print(counts.to_string(index=False))
    elif len(table) == 2:
        table.drop(columns="selected").to_csv(out / "pilot_epoch1_validation.csv", index=False)
    else:
        raise RuntimeError("Only one run has finished; not publishing a partial comparison")


if __name__ == "__main__":
    main()
