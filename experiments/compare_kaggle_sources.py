"""Compare training sources on common TSV validation rows, never on test."""
import math

import pandas as pd

from matched_v2 import ROOT, RUNS, TSV, development
from verify_matched_pilot import verify_predictions


OUT = ROOT / "results/matched_v2"
AUDIT = ROOT / "results/source_audit_v2"
KEY = ["model", "learning_rate", "seed"]


def compare_epochs():
    previous = pd.read_csv(AUDIT / "validation_epochs.csv")
    old = previous.loc[previous.scope == "hate_speech_tsv"].rename(
        columns={"macro_f1": "f1_macro", "positive_recall": "recall_positive", "one_class": "collapse"})
    current = pd.read_csv(OUT / "kaggletsv_tuning_epochs.csv")
    assert len(current) == len(old) == 64
    assert current.validation_rows.eq(684).all() and old.rows.eq(684).all()
    assert current.seed_role.eq("tuning").all()
    _, val = development(TSV)
    for job in current.itertuples():
        name = f"{job.model}_lr{job.learning_rate:g}_seed{job.seed}"
        original = RUNS / f"Kaggle_{name}"
        oldfile = original / f"validation_step_{208*job.epoch}.csv"
        if job.epoch == 1 and not oldfile.exists():
            oldfile = original / "selected_validation_after_1.csv"
        a = pd.read_csv(oldfile)
        a = a[a.row.isin(val.row)].reset_index(drop=True)
        b = pd.read_csv(RUNS / f"{TSV}_{name}" / f"validation_step_{199*job.epoch}.csv")
        for frame in (a, b):
            pd.testing.assert_frame_equal(frame[["row", "label"]], val[["row", "label"]])
    fields = KEY + ["epoch", "tp", "fp", "tn", "fn", "f1_macro", "recall_positive", "collapse"]
    table = old[fields].merge(current[fields], on=KEY+["epoch"], validate="1:1",
                              suffixes=("_both", "_tsv"))
    assert len(table) == 64
    table["f1_change"] = table.f1_macro_tsv - table.f1_macro_both
    table.to_csv(OUT / "kaggletsv_matched_epochs.csv", index=False)
    # Use identical selection rows, with the earliest epoch winning exact ties.
    ordered = table.sort_values(KEY + ["epoch"])
    rates = []
    for scope in ("both", "tsv"):
        f1 = "f1_macro_" + scope
        selected = ordered.loc[ordered.groupby(KEY)[f1].idxmax()]
        scores = selected.groupby(KEY[:2])[f1].mean().rename(f1)
        counts = ordered.groupby(KEY[:2])["collapse_" + scope].sum()
        rates.extend([scores, counts])
    summary = pd.concat(rates, axis=1)
    summary.to_csv(OUT / "kaggletsv_matched_rates.csv")
    print(summary.to_string())
    print(ordered[ordered.tp_tsv.gt(0)].groupby(KEY).epoch.min().rename("first_tsv_hit"))


def compare_probes():
    keys = KEY + ["group", "frame", "rows"]
    previous = pd.concat([pd.read_csv(AUDIT / "word_probes.csv"),
                          pd.read_csv(OUT / "kaggle_mbert3e_probes.csv")])
    current = pd.concat([pd.read_csv(OUT / "kaggletsv_word_probes.csv"),
                         pd.read_csv(OUT / "kaggletsv_mbert3e_probes.csv")])
    fields = keys + ["flagged", "selected_epoch"]
    paired = previous[fields].merge(current[fields], on=keys, validate="1:1",
                                    suffixes=("_both", "_tsv"))
    assert len(paired) == 120 and paired.rows.sum() == 2600
    paired.to_csv(OUT / "kaggletsv_matched_probes.csv", index=False)
    print(paired[paired.group != "validation_list"].groupby(KEY+["frame"])[
        ["flagged_both", "flagged_tsv"]].sum().to_string())


if __name__ == "__main__":
    baselines = pd.read_csv(OUT / "kaggletsv_baseline_validation.csv")
    assert len(baselines) == 2
    for row in baselines.itertuples():
        saved = RUNS / "baselines" / f"{TSV}_{row.model}_validation.csv"
        for field, score in verify_predictions(saved, TSV).items():
            assert math.isclose(score, getattr(row, field))
    compare_epochs()
    compare_probes()
