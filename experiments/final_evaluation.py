"""Lock selected weights, then score held-out rows once. Reports use saved decisions."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from kaggle_grid import OUT, final_jobs, folder
from matched_v2 import (CONDITIONS, FINAL_SEEDS, RUNS, TSV, development, membership,
                        save_json)
from paired_macro_f1 import paired_gap
from run_cross_dataset_baselines import compute_metrics, make_models
from verify_matched_pilot import verify_run


LOCAL = RUNS / "final_test"
LOCK = OUT / "final_selections.csv"
SIZES = {"Kaggle": 711, "CM": 403, "THAR": 1730, TSV: 673}
MODELS = ("mbert", "muril")
SHARED = "Kaggle_on_TSV"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def selections():
    records = []
    for ds in CONDITIONS:
        table = pd.read_csv(OUT / f"{ds.lower()}_final_validation.csv")
        assert len(table) == 40 and table.seed_role.eq("final").all()
        for model, lr, seed, dataset in final_jobs(ds):
            run = folder(model, lr, seed, ds)
            rows = list(verify_run(model, lr, seed, ds))
            assert len(rows) == 4 and sum(r["selected"] for r in rows) == 1
            best = max(rows, key=lambda r: r["f1_macro"])
            chosen = table[table.selected & table.model.eq(model) & table.seed.eq(seed)]
            assert best["selected"] and chosen.epoch.item() == best["epoch"]
            assert np.isclose(chosen.f1_macro.item(), best["f1_macro"])
            step = json.loads((run / "finished.json").read_text())["best_step"]
            ckpt = run / f"checkpoint-{step}"
            records.append(dict(dataset=dataset, model=model, seed=seed, lr=lr,
                                epoch=best["epoch"], step=step,
                                weights=digest(ckpt / "model.safetensors"),
                                tokenizer=digest(ckpt / "tokenizer.json"),
                                config=digest(ckpt / "config.json")))
    return pd.DataFrame(records)


def checkpoint(row):
    return folder(row.model, row.lr, row.seed, row.dataset) / f"checkpoint-{row.step}"


def heldout(ds):
    rows, source = membership(ds)
    test = rows.loc[rows.split == "test"].reset_index(drop=True)
    assert len(test) == SIZES[ds] and test.row.is_unique
    original = pd.read_csv(source, dtype=str, keep_default_na=False).iloc[test.row]
    assert np.array_equal(original.label.astype(int), test.label)
    if ds == "CM":
        assert original.split.eq("test").all()
    test["text"] = original.text.to_numpy()
    return test


@torch.inference_mode()
def predict(ckpt, texts):
    tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, local_files_only=True).eval()
    result = []
    for start in range(0, len(texts), 16):
        batch = tok(texts[start:start + 16], padding=True, truncation=True,
                    max_length=256, return_tensors="pt")
        logits = model(**batch).logits
        assert torch.isfinite(logits).all()
        result.extend(logits.argmax(-1).tolist())
    return result


def validated(frame, reference):
    pd.testing.assert_frame_equal(frame[["row", "label"]], reference[["row", "label"]])
    assert frame.row.is_unique and frame.pred.isin([0, 1]).all()
    return frame


def read_or_score(path, test, infer=None):
    if not path.exists():
        if infer is None:
            raise RuntimeError(f"Missing predictions: {path.name}")
        frame = test[["row", "label"]].assign(pred=infer())
        tmp = path.with_suffix(".tmp")
        validated(frame, test).to_csv(tmp, index=False)
        tmp.replace(path)
        print("Saved", path.name, flush=True)
    return validated(pd.read_csv(path), test)


def score():
    expected = pd.read_csv(LOCK)
    pd.testing.assert_frame_equal(selections(), expected)
    LOCAL.mkdir(exist_ok=True)
    if (LOCAL / "complete.json").exists():
        raise RuntimeError("Test pass already complete. Use report.")
    state = LOCAL / "start.json"
    if state.exists():
        assert json.loads(state.read_text())["lock"] == digest(LOCK)
    else:
        assert not list(LOCAL.glob("*.csv"))
        save_json(state, dict(lock=digest(LOCK), pid=os.getpid()))
    for ds in CONDITIONS:
        train, _ = development(ds)
        test = heldout(ds)
        for row in expected[expected.dataset == ds].itertuples():
            path = LOCAL / f"{ds}_{row.model}_{row.seed}.csv"
            read_or_score(path, test, lambda: predict(checkpoint(row), test.text.tolist()))
        for name, pipeline in make_models().items():
            pipeline.set_params(classifier__random_state=101)
            read_or_score(LOCAL / f"{ds}_{name}.csv", test,
                          lambda: pipeline.fit(train.text, train.label).predict(test.text))
    paths = sorted(LOCAL.glob("*.csv"))
    assert len(paths) == 48
    save_json(LOCAL / "complete.json", {p.name: digest(p) for p in paths})


def common_rows(full, subset):
    sliced = full[full.row.isin(subset.row)].reset_index(drop=True)
    return validated(sliced, subset)


def contrast(scope, labels, first, second, direction, draws=10000):
    result = paired_gap(labels, first, second, draws=draws)
    lo, hi = result["row_interval"]
    return dict(scope=scope, direction=direction, test_rows=len(labels),
                gap=result["mbert_minus_muril"], lower=lo, upper=hi)


def report():
    assert json.loads((LOCAL / "start.json").read_text())["lock"] == digest(LOCK)
    hashes = json.loads((LOCAL / "complete.json").read_text())
    assert len(hashes) == 48 and all(digest(LOCAL / p) == h for p, h in hashes.items())
    records, gaps, decisions = [], [], {}
    for scope in (*CONDITIONS, SHARED):
        source = "Kaggle" if scope == SHARED else scope
        target = TSV if scope == SHARED else scope
        reference = heldout(target)
        labels = reference.label.to_numpy()
        for model in (*MODELS, *make_models()):
            predictions = []
            for seed in (FINAL_SEEDS if model in MODELS else [None]):
                suffix = f"_{seed}" if seed is not None else ""
                path = LOCAL / f"{source}_{model}{suffix}.csv"
                frame = pd.read_csv(path)
                if scope == SHARED:
                    frame = common_rows(frame, reference)
                pred = validated(frame, reference).pred.to_numpy()
                predictions.append(pred)
                records.append(dict(scope=scope, model=model, seed=seed or "fixed",
                                    rows=len(pred), one_class=int(len(np.unique(pred)) == 1),
                                    **compute_metrics(labels, pred)))
            decisions[scope, model] = np.stack(predictions)
        gaps.append(contrast(scope, labels, decisions[scope, "mbert"], decisions[scope, "muril"],
                             "mbert_minus_muril"))
    for model in MODELS:
        gaps.append(contrast(model, labels, decisions[TSV, model], decisions[SHARED, model],
                             "tsv_only_minus_two_sources"))
    df = pd.DataFrame(records)
    summary = df.groupby(["scope", "model"]).agg(
        runs=("seed", "size"), mean_f1=("f1_macro", "mean"), sd_f1=("f1_macro", "std"),
        mean_positive_f1=("f1_positive", "mean"), sd_positive_f1=("f1_positive", "std"),
        mean_recall=("recall_positive", "mean"), mean_precision=("precision_positive", "mean"),
        collapses=("one_class", "sum")).reset_index()
    assert len(df) == 60 and len(summary) == 20
    for name, table in [("per_run", df), ("summary", summary), ("paired", pd.DataFrame(gaps))]:
        table.to_csv(OUT / f"final_test_{name}.csv", index=False)
    print(summary.to_string(index=False))
    print(pd.DataFrame(gaps).to_string(index=False))


def synthetic():
    from tempfile import TemporaryDirectory
    x = pd.DataFrame({"row": [9, 2, 7, 3], "label": [1, 0, 1, 0]})
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "synthetic.csv"
        full = read_or_score(dest, x, lambda: x.label)
        assert read_or_score(dest, x, lambda: 1/0).equals(full)
        subset = x.iloc[1:].reset_index(drop=True)
        assert common_rows(full, subset).row.tolist() == [2, 7, 3]
        try:
            common_rows(full, subset.iloc[::-1].reset_index(drop=True))
        except AssertionError:
            pass
        else:
            raise AssertionError("Row order mismatch not rejected")
    a = np.tile(x.label, (5, 1))
    b = 1 - a
    for first, second, gap in [(a, b, 1.), (b, a, -1.), (a, a, 0.)]:
        result = contrast("toy", x.label, first, second, "toy", 500)
        assert result["gap"] == gap and result["lower"] <= gap <= result["upper"]
    print("Synthetic caching, alignment, gap and interval checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires enabled assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "lock", "score", "report"))
    mode = parser.parse_args().mode
    torch.set_num_threads(6)
    if mode == "check":
        synthetic()
    elif mode == "lock":
        synthetic()
        selections().to_csv(LOCK, index=False, mode="x")
    elif mode == "score":
        score()
    else:
        report()
