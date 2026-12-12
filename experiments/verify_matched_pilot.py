"""Recompute validation scores and check restart state for the first Kaggle pair."""
import json
import math

import pandas as pd
import torch
from safetensors import safe_open

from matched_v2 import MANIFEST, ROOT, RUNS, development
from run_cross_dataset_baselines import compute_metrics


def verify_predictions(path, dataset):
    _, expected = development(dataset)
    df = pd.read_csv(path)
    if not df[["row", "label"]].equals(expected[["row", "label"]]) or not df.pred.isin([0, 1]).all():
        raise ValueError(f"Invalid validation predictions: {path.name}")
    return compute_metrics(df.label, df.pred)


def verify_checkpoint(path):
    state = json.loads((path / "trainer_state.json").read_text())
    assert (path / "complete").is_file()
    assert state["global_step"] == 208 and state["max_steps"] == 832
    assert state["epoch"] == 1 and state["best_global_step"] == 208
    with safe_open(path / "model.safetensors", framework="pt") as tensors:
        assert tensors.get_tensor("classifier.weight").size(0) == 2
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


def main():
    out = ROOT / "results/matched_v2"
    baselines = pd.read_csv(out / "baseline_validation.csv")
    assert len(baselines) == 6
    for row in baselines.itertuples():
        metrics = verify_predictions(RUNS / "baselines" / f"{row.dataset}_{row.model}_validation.csv", row.dataset)
        for key, value in metrics.items():
            assert math.isclose(value, getattr(row, key))
    print("All six baseline validation scores reproduced.")
    scores = []
    for name in ("mbert", "muril"):
        run = RUNS / f"Kaggle_{name}_lr2e-05_seed101"
        config = json.loads((run / "config.json").read_text())
        assert config["manifest"] == MANIFEST
        saved = json.loads((run / "paused_1.json").read_text())["history"][0]
        metrics = verify_predictions(run / "selected_validation_after_1.csv", "Kaggle")
        assert math.isclose(metrics["f1_macro"], verify_checkpoint(run / "checkpoint-208"))
        assert math.isclose(metrics["f1_macro"], saved["eval_f1_macro"])
        assert math.isclose(metrics["recall_positive"], saved["eval_recall_hate"])
        assert metrics["tp"] + metrics["fp"] == saved["eval_positive_count"]
        scores.append(dict(dataset="Kaggle", model=name, seed=101, learning_rate=2e-5,
                           epoch=1, validation_rows=config["validation_rows"],
                           collapse=saved["eval_collapse"], **metrics))
    table = pd.DataFrame(scores)
    print(table.to_string(index=False))
    table.to_csv(out / "pilot_epoch1_validation.csv", index=False)


if __name__ == "__main__":
    main()
