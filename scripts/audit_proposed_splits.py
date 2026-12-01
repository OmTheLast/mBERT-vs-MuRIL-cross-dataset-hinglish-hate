"""Audit fixed split proposals. No model weights, fitting or final-test scoring."""
import argparse
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from analyze_datasets import DATASETS, ROOT, script_bucket


SOURCES = {"Kaggle": "kaggle_hinglish_hate", "CM": "cm_splits_codemixed", "THAR": "thar_religion"}
TOKENIZERS = {
    "mBERT": ("bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"),
    "MuRIL": ("google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(text):
    s = unicodedata.normalize("NFC", text).casefold()
    s = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", s)
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in s).split())


def similar_pairs(keys):
    # Rare-first prefix filter: sets meeting J >= .9 must share a prefix item.
    shingles = {s: {s[i:i+5] for i in range(len(s)-4)} for s in keys if len(s) >= 5}
    freq = Counter(g for grams in shingles.values() for g in grams)
    index = defaultdict(list)
    for s, grams in shingles.items():
        n = len(grams)
        prefix = sorted(grams, key=lambda g: (freq[g], g))[:n - (9*n+9)//10 + 1]
        candidates = {k for g in prefix for k in index[g]}
        for k in sorted(candidates):
            other = shingles[k]
            if 10 * min(n, len(other)) < 9 * max(n, len(other)):
                continue
            hit = len(grams & other)
            if 10 * hit >= 9 * (n + len(other) - hit):
                yield k, s
        for g in prefix:
            index[g].append(s)


def main(local, out):
    local.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    rows, checks = [], []
    for name, dataset in SOURCES.items():
        path = DATASETS[dataset]["path"]
        checks.append((path.name, sha(path.read_bytes())))
        src = pd.read_csv(path, dtype=str, keep_default_na=False)
        for i, row in src.iterrows():
            native = row.get("split", "")
            assert row.label in ("0", "1") and (name != "CM" or native in ("train", "val", "test"))
            rows.append(dict(dataset=name, row=int(i), text=row.text, label=int(row.label),
                             script=script_bucket(row.text), native=native, key=key(row.text)))
    df = pd.DataFrame(rows)
    parents = {s: s for s in df.key.unique()}

    def root(s):
        while parents[s] != s:
            parents[s] = parents[parents[s]]
            s = parents[s]
        return s

    for a, b in similar_pairs(parents):
        ra, rb = root(a), root(b)
        parents[max(ra, rb)] = min(ra, rb)
    df["cluster"] = [sha(root(s).encode()) for s in df.key]
    df["status"] = "retained"
    df["split"] = ""
    df["exact_repeat"] = df.duplicated(["dataset", "text"], keep=False)
    df["exact_conflict"] = df.groupby(["dataset", "text"]).label.transform("nunique") > 1
    df["cross_source"] = df.groupby("cluster").dataset.transform("nunique") > 1
    cm = df.dataset.eq("CM")
    df["cm_cross_split"] = False
    df.loc[cm, "cm_cross_split"] = df[cm].groupby("cluster").native.transform("nunique") > 1
    for _, g in df.groupby("cluster", sort=False):
        if not g.key.iloc[0]:
            reason = "empty_normalized_key"
        elif g.cross_source.any():
            reason = "cross_source_review"
        elif g.text.nunique() > 1:
            reason = "nonidentical_review"
        elif g.label.nunique() > 1:
            reason = "exact_label_conflict"
        else:
            if len(g) > 1:
                # Keep an existing test occurrence ahead of validation and train.
                keep = min(g.index, key=lambda i: ({"test": 0, "val": 1}.get(df.at[i, "native"], 2), i))
                df.loc[g.index.drop(keep), "status"] = "exact_copy"
            continue
        df.loc[g.index, "status"] = reason
    ok = df.status.eq("retained")
    df.loc[ok & cm, "split"] = df.loc[ok & cm, "native"]
    for _, g in df[ok & ~cm].groupby(["dataset", "label", "script"]):
        ids = sorted(g.index, key=lambda i: sha(("proposal-v1:42:" + df.at[i, "cluster"]).encode()))
        # Round cumulative boundaries within each stratum.
        a, b = round(.70*len(ids)), round(.85*len(ids))
        for split, part in zip(("train", "val", "test"), (ids[:a], ids[a:b], ids[b:])):
            df.loc[part, "split"] = split
    kept = df[ok]
    assert kept.cluster.is_unique and set(kept.split) == {"train", "val", "test"}
    assert (df.loc[cm & ok, "split"] == df.loc[cm & ok, "native"]).all()
    assert kept.groupby(["dataset", "split"]).label.nunique().eq(2).all()
    assert len(kept.groupby(["dataset", "split"])) == 9

    manifest = local / "proposed_assignments.csv"
    df.drop(columns=["text", "key"]).to_csv(manifest, index=False)
    checks.append((manifest.name, sha(manifest.read_bytes())))
    pd.DataFrame(checks, columns=["file", "sha256"]).to_csv(out/"checksums.csv", index=False)
    counts = df.groupby(["dataset", "status"]).size().unstack(fill_value=0)
    for c in ("exact_repeat", "exact_conflict", "cross_source", "cm_cross_split"):
        counts[c + "_rows"] = df.groupby("dataset")[c].sum()
    counts["input_rows"] = df.groupby("dataset").size()
    counts.to_csv(out/"audit_counts.csv")
    kept.groupby(["dataset", "split", "label", "script"]).size().rename("rows").to_csv(out/"composition.csv")
    dev = kept[kept.split.isin(["train", "val"])].copy()
    stats = []
    for model, (repo, revision) in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
        lengths = [len(x) for x in tok(dev.text.tolist(), truncation=False, padding=False,
                                        add_special_tokens=True, verbose=False)["input_ids"]]
        for (ds, split, script), g in dev.assign(length=lengths).groupby(["dataset", "split", "script"]):
            stats.append((ds, split, script, model, len(g), (g.length > 128).sum(),
                          (g.length > 256).sum(), g.length.max()))
    pd.DataFrame(stats, columns=["dataset", "split", "script", "model", "rows", "over128",
                                 "over256", "max_tokens"]).to_csv(out/"truncation.csv", index=False)
    print(counts.to_string())
    print(kept.groupby(["dataset", "split"]).size().unstack().to_string())
    print("Proposed manifest SHA-256:", checks[-1][1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=ROOT/"data/processed/split_audit_v1")
    parser.add_argument("--out", type=Path, default=ROOT/"results/split_audit_v1")
    args = parser.parse_args()
    main(args.local, args.out)
