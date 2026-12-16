"""Validation-only matched experiments. No test split option or random resplitting."""
import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)

from train_transformer import ROOT, MODEL_CHECKPOINTS, compute_metrics


DATA = ROOT / "data/processed"
RUNS = ROOT / "runs/matched_v2"
FILES = {"Kaggle": "kaggle_hinglish_hate.csv", "CM": "cm_splits_codemixed.csv",
         "THAR": "thar_religion.csv"}
REVISIONS = {"mbert": "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
             "muril": "afd9f36c7923d54e97903922ff1b260d091d202f"}
RATES = (1e-5, 2e-5, 3e-5, 5e-5)
SEEDS = (101, 202)
FINAL_SEEDS = (7, 13, 42, 73, 97)
if set(SEEDS) & set(FINAL_SEEDS):
    raise ValueError("Tuning and final seeds must be disjoint")
MANIFEST = "cc027e69f0c42494ce46a2cec83f3f6ad87d34e16cf9bc82ee678e5e40b1a9e7"
TSV = "KaggleTSV"
CONDITIONS = (*FILES, TSV)
FINAL_RATES = {
    "Kaggle": {"mbert": 1e-5, "muril": 3e-5},
    "CM": {"mbert": 5e-5, "muril": 2e-5},
    "THAR": {"mbert": 1e-5, "muril": 2e-5},
    TSV: {"mbert": 3e-5, "muril": 3e-5},
}
LOCK = ROOT / "results/matched_v2/kaggle_tsv_membership.csv"


def membership(dataset):
    source_name = "Kaggle" if dataset == TSV else dataset
    with (ROOT / "results/split_audit_v1/checksums.csv").open() as f:
        checks = {r["file"]: r["sha256"] for r in csv.DictReader(f)}
    manifest = DATA / "split_audit_v1/proposed_assignments.csv"
    source = DATA / FILES[source_name]
    if checks[manifest.name] != MANIFEST:
        raise ValueError("Unexpected assignment version")
    for path in (manifest, source):
        if hashlib.sha256(path.read_bytes()).hexdigest() != checks[path.name]:
            raise ValueError(f"Modified input: {path.name}")
    m = pd.read_csv(manifest, keep_default_na=False)
    kept = m[m.status == "retained"]
    if not kept.cluster.is_unique or set(kept.split) != {"train", "val", "test"}:
        raise ValueError("Invalid partition or repeated cluster")
    rows = kept[kept.dataset == source_name].copy()
    if dataset == TSV:
        origins = pd.read_csv(source, usecols=["source"]).source.iloc[rows.row]
        rows = rows.loc[origins.eq("hate_speech_tsv").to_numpy()]
    return rows, source


def membership_table(rows):
    records = []
    for split in ("train", "val", "test"):
        ids = rows.loc[rows.split == split, "row"]
        digest = hashlib.sha256("".join(f"{i}\n" for i in ids).encode()).hexdigest()
        records.append(dict(split=split, rows=len(ids), sha256=digest))
    return pd.DataFrame(records)


def development(dataset):
    rows, source = membership(dataset)
    if dataset == TSV and not membership_table(rows).equals(pd.read_csv(LOCK)):
        raise ValueError("Changed TSV membership")
    dev = rows[rows.split.isin(["train", "val"])].copy()
    original = pd.read_csv(source, dtype=str, keep_default_na=False).iloc[dev.row]
    if not np.array_equal(original.label.astype(int), dev.label):
        raise ValueError("Label alignment failure")
    if dataset == "CM" and not np.array_equal(original.split, dev.split):
        raise ValueError("CM source split changed")
    dev["text"] = original.text.to_numpy()
    return tuple(dev[dev.split == s].reset_index(drop=True) for s in ("train", "val"))


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


class RecoverableTrainer(Trainer):
    # Trainer 4.57.6 stores CPU/CUDA RNG but not Apple GPU RNG.
    def _save_rng_state(self, output_dir):
        super()._save_rng_state(output_dir)
        if self.args.device.type == "mps":
            torch.save(torch.mps.get_rng_state(), Path(output_dir) / "mps_rng.pt")

    def _load_rng_state(self, checkpoint):
        super()._load_rng_state(checkpoint)
        if self.args.device.type == "mps":
            torch.mps.set_rng_state(torch.load(Path(checkpoint) / "mps_rng.pt", map_location="cpu",
                                               weights_only=True))


class Progress(TrainerCallback):
    def __init__(self, pause):
        self.pause = pause

    def on_step_end(self, args, state, control, **kwargs):
        if args.device.type == "mps" and state.global_step % 50 == 0:
            torch.mps.empty_cache()
        if state.global_step % 100 == 0:
            control.should_save = True

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.pause:
            control.should_training_stop = True

    def on_save(self, args, state, control, **kwargs):
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        required = ["model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                    "trainer_state.json"]
        if args.device.type == "mps":
            required.append("mps_rng.pt")
        if not all((folder / key).stat().st_size > 0 for key in required):
            raise RuntimeError("Incomplete checkpoint")
        (folder / "complete").touch()
        print(f"Recovery checkpoint: {folder.name}", flush=True)


def encode(frame, tokenizer):
    batch = tokenizer(frame.text.tolist(), truncation=True, max_length=256)
    return [dict(zip(batch.keys(), values), labels=int(y))
            for values, y in zip(zip(*batch.values()), frame.label)]


def tune(args):
    if args.final:
        if (args.seed not in FINAL_SEEDS or args.lr != FINAL_RATES[args.dataset][args.model]
                or args.pause_after_epoch):
            raise ValueError("Outside locked final settings")
    elif args.seed not in SEEDS or args.lr not in RATES:
        raise ValueError("Outside the tuning grid")
    train, val = development(args.dataset)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise RuntimeError("Accelerator unavailable; pass --allow-cpu only for intentional CPU runs")
    if shutil.disk_usage(ROOT).free < 25 * 2**30:
        raise RuntimeError("Less than 25 GiB free; review storage before tuning")
    run = RUNS / f"{args.dataset}_{args.model}_lr{args.lr:g}_seed{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    config = dict(dataset=args.dataset, model=args.model, lr=args.lr, seed=args.seed, device=device,
                  seed_role="final" if args.final else "tuning",
                  revision=REVISIONS[args.model], manifest=MANIFEST, epochs=4, max_length=256,
                  train_rows=len(train), validation_rows=len(val), batch_size=16,
                  warmup_ratio=0.1, weight_decay=0.01, torch=str(torch.__version__),
                  transformers=transformers.__version__)
    # Limit the number of sequence shapes cached by MPS on long THAR batches.
    if args.dataset == "THAR":
        config["pad_to_multiple_of"] = 32
    print(json.dumps(config), flush=True)
    record = run / "config.json"
    resume = None
    if (run / "finished.json").exists():
        raise ValueError("Already finished")
    if record.exists():
        if not args.resume or json.loads(record.read_text()) != config:
            raise ValueError("Existing run: use --resume with identical settings")
        valid = [p.parent for p in run.glob("checkpoint-*/complete")]
        if valid:
            resume = str(max(valid, key=lambda p: int(p.name.split("-")[-1])))
        print("Resuming from", resume or "initialization (no complete checkpoint)", flush=True)
    else:
        save_json(record, config)
    save_json(run / "process.json", {"pid": os.getpid(), "resume": resume})
    set_seed(args.seed)
    params = dict(revision=config["revision"], local_files_only=True)
    repo = MODEL_CHECKPOINTS[args.model]
    snapshot = snapshot_download(repo, **params)
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(snapshot, num_labels=2, local_files_only=True)
    settings = TrainingArguments(
        output_dir=str(run), seed=args.seed, data_seed=args.seed,
        per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=config["batch_size"],
        learning_rate=args.lr, num_train_epochs=config["epochs"], optim="adamw_torch",
        warmup_ratio=config["warmup_ratio"], weight_decay=config["weight_decay"],
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        save_only_model=False, load_best_model_at_end=True, metric_for_best_model="f1_macro",
        greater_is_better=True, dataloader_pin_memory=False, disable_tqdm=True,
        logging_steps=25, report_to="none")

    def metrics(pred):
        y = pred.predictions.argmax(axis=1)
        if not np.array_equal(val.label, pred.label_ids):
            raise ValueError("Validation order changed")
        # Keep each epoch's decisions even after Trainer rotates the model files.
        if trainer.is_in_train:
            path = run / f"validation_step_{trainer.state.global_step}.csv"
            tmp = path.with_suffix(".tmp")
            val[["row", "label"]].assign(pred=y).to_csv(tmp, index=False)
            tmp.replace(path)
        return {**compute_metrics(pred), "collapse": int(len(np.unique(y)) == 1),
                "positive_count": int(y.sum())}

    trainer = RecoverableTrainer(model=model, args=settings, train_dataset=encode(train, tok),
                                 eval_dataset=encode(val, tok), compute_metrics=metrics,
                                 data_collator=DataCollatorWithPadding(
                                     tok, pad_to_multiple_of=config.get("pad_to_multiple_of")),
                                 callbacks=[Progress(args.pause_after_epoch)])
    trainer.train(resume_from_checkpoint=resume)
    history = [r for r in trainer.state.log_history if "eval_f1_macro" in r]
    epoch = len(history)
    if not epoch or (not args.pause_after_epoch and epoch != config["epochs"]):
        raise RuntimeError("Unexpected number of validation passes")
    best = trainer.predict(trainer.eval_dataset, metric_key_prefix="validation")
    if not np.isclose(best.metrics["validation_f1_macro"], trainer.state.best_metric):
        raise RuntimeError("Selected validation checkpoint failed replay")
    val[["row", "label"]].assign(pred=best.predictions.argmax(axis=1)).to_csv(
        run / f"selected_validation_after_{epoch}.csv", index=False)
    summary = dict(history=history, best_step=trainer.state.best_global_step,
                   best_validation_f1=trainer.state.best_metric)
    save_json(run / ("finished.json" if epoch == config["epochs"] else f"paused_{epoch}.json"), summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=CONDITIONS, required=True)
    p.add_argument("--model", choices=MODEL_CHECKPOINTS, required=True)
    p.add_argument("--lr", type=float, choices=RATES, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS + FINAL_SEEDS, required=True)
    p.add_argument("--final", action="store_true", help="Use only the locked final rates and seeds")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pause-after-epoch", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    tune(p.parse_args())
