"""Offline preflight: verify all frozen assignments and both tokenizer paths."""
import pandas as pd
from matched_v2 import (DATA, ROOT, MODEL_CHECKPOINTS, REVISIONS, AutoTokenizer,
                       DataCollatorWithPadding, development, encode, snapshot_download)


def main():
    manifest = pd.read_csv(DATA / "split_audit_v1/proposed_assignments.csv")
    for ds, sizes in {"Kaggle": (3314, 709, 711), "CM": (2874, 381, 403),
                      "THAR": (8076, 1733, 1730)}.items():
        train, val = development(ds)
        source = manifest[manifest.dataset == ds]
        test = source[source.split == "test"]
        assert (len(train), len(val), len(test)) == sizes
        assert set(train.row).isdisjoint(val.row)
        assert set(train.row) | set(val.row) == set(source[source.split.isin(["train", "val"])].row)
        assert set(pd.concat([train, val]).row).isdisjoint(test.row)
        print(ds, sizes, "passed")
    audit = pd.read_csv(ROOT / "results/split_audit_v1/truncation.csv")
    for model, name in MODEL_CHECKPOINTS.items():
        folder = snapshot_download(name, revision=REVISIONS[model], local_files_only=True)
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        batch = DataCollatorWithPadding(tok)(encode(train.iloc[:16], tok))
        assert batch["labels"].tolist() == train.label.tolist()[:16]
        assert batch["input_ids"].shape[1] <= 256
        for ds in audit.dataset.unique():
            dev = pd.concat(development(ds), ignore_index=True)
            ids = tok(dev.text.tolist(), truncation=False, verbose=False)["input_ids"]
            dev["n"] = [len(seq) for seq in ids]
            records = audit[(audit.dataset == ds) & (audit.model.str.lower() == model)]
            assert records.rows.sum() == len(dev)
            for row in records.itertuples():
                n = dev.loc[(dev.split == row.split) & (dev.script == row.script), "n"]
                assert (len(n), (n > 128).sum(), (n > 256).sum(), n.max()) == (
                    row.rows, row.over128, row.over256, row.max_tokens)
        print(model, "passed")


if __name__ == "__main__":
    main()
