"""Read frozen metadata and validation predictions. Write only separate audit tables."""
import hashlib

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from matched_v2 import DATA, FILES, MANIFEST, RATES, ROOT, RUNS, SEEDS


OUT = ROOT / "results/source_audit_v2"
TSV = "hate_speech_tsv"
LIST = "profanity_list"
KEYS = ["model", "learning_rate", "seed"]


def metadata():
    checks = pd.read_csv(ROOT / "results/split_audit_v1/checksums.csv").set_index("file").sha256
    manifest = DATA / "split_audit_v1/proposed_assignments.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("Split manifest changed")
    m = pd.read_csv(manifest, keep_default_na=False)
    frames = []
    for name, filename in FILES.items():
        path = DATA / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != checks[filename]:
            raise ValueError(f"Source changed: {name}")
        parts = ["train", "val", "test"] if name == "Kaggle" else ["train", "val"]
        frame = m[(m.dataset == name) & (m.status == "retained") & m.split.isin(parts)].copy()
        original = pd.read_csv(path, keep_default_na=False).iloc[frame.row]
        if not (frame.label.to_numpy() == original.label.to_numpy()).all():
            raise ValueError("Row alignment failure")
        frame["source"] = original.source.to_numpy()
        if name == "Kaggle":
            # Use the raw file's word counts, in the preparation script's row order.
            raw = pd.read_csv(ROOT / "combined_hate_speech_dataset.csv",
                              usecols=["text", "hate_label", "source", "language", "word_count"])
            raw["text"] = raw.text.fillna("").astype(str)
            raw = raw.drop_duplicates(["text", "hate_label"])
            raw = raw[raw.language.str.lower() == "hinglish"].reset_index(drop=True).iloc[frame.row]
            assert raw.text.equals(original.text) and raw.source.equals(original.source)
            assert raw.hate_label.equals(original.label)
            assert raw.word_count.eq(raw.text.str.split().str.len()).all()
            frame["words"] = raw.word_count.to_numpy()
        else:
            frame["words"] = original.text.str.split().str.len().to_numpy()
        frames.append(frame)
    meta = pd.concat(frames, ignore_index=True)
    meta["single_word"] = meta.words.eq(1)
    for fields, filename in [(["source"], "source"), (["single_word"], "single_word"),
                             (["source", "single_word"], "joint"), (["words"], "word_count")]:
        counts = meta.groupby(["dataset", "split", *fields, "label"]).size().unstack(fill_value=0)
        counts.columns = ["negative", "positive"]
        counts.to_csv(OUT / f"{filename}_labels.csv")
    return meta


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    # For the list-only subset, F1 with a fixed two-label denominator is
    # descriptive only. There is no negative example on which to test specificity.
    return dict(rows=len(y), tn=tn, fp=fp, fn=fn, tp=tp,
                macro_f1=f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
                positive_recall=tp / (tp + fn), one_class=int(pred.nunique() == 1),
                all_negative=int(pred.eq(0).all()), all_positive=int(pred.eq(1).all()))


def rescore(meta):
    val = meta[(meta.dataset == "Kaggle") & (meta.split == "val")].reset_index(drop=True)
    assert val.source.value_counts().to_dict() == {TSV: 684, LIST: 25}
    old = pd.read_csv(ROOT / "results/matched_v2/kaggle_tuning_epochs.csv")
    assert len(old) == 64 and not old.duplicated(KEYS + ["epoch"]).any()
    rows = []
    for r in old.itertuples():
        assert r.dataset == "Kaggle" and r.seed in SEEDS and r.learning_rate in RATES
        run = RUNS / f"Kaggle_{r.model}_lr{r.learning_rate:g}_seed{r.seed}"
        path = run / f"validation_step_{208*r.epoch}.csv"
        if not path.exists() and r.epoch == 1 and (run / "paused_1.json").exists():
            path = run / "selected_validation_after_1.csv"
        pred = pd.read_csv(path)
        assert pred[["row", "label"]].equals(val[["row", "label"]])
        assert pred.pred.isin([0, 1]).all()
        for scope in ["full", TSV, LIST]:
            p = pred if scope == "full" else pred[val.source == scope]
            scores = metrics(p.label, p.pred)
            if scope == "full":
                assert all(scores[k] == getattr(r, k) for k in ("tp", "fp", "tn", "fn"))
                assert abs(scores["macro_f1"] - r.f1_macro) < 1e-12
                assert scores["one_class"] == r.collapse
            rows.append(dict(model=r.model, learning_rate=r.learning_rate, seed=r.seed,
                             epoch=r.epoch, scope=scope, selected_on_full=r.selected, **scores))
    df = pd.DataFrame(rows).sort_values(KEYS + ["epoch", "scope"])
    df.to_csv(OUT / "validation_epochs.csv", index=False)
    totals = df.groupby(["model", "scope"]).agg(epochs=("epoch", "size"),
        one_class=("one_class", "sum"), all_negative=("all_negative", "sum"),
        all_positive=("all_positive", "sum"))
    totals.to_csv(OUT / "prediction_counts.csv")
    print(totals.to_string())
    # Counterfactual selection uses the original tie rules. No models are refit.
    comparison = df[df.scope != LIST]
    winners = comparison.loc[comparison.groupby(KEYS + ["scope"]).macro_f1.idxmax()]
    winners.to_csv(OUT / "best_epochs.csv", index=False)
    rates = winners.groupby(["model", "scope", "learning_rate"]).agg(
        seeds=("seed", "nunique"), mean_macro_f1=("macro_f1", "mean"),
        mean_recall=("positive_recall", "mean")).reset_index()
    assert len(rates) == 16 and rates.seeds.eq(2).all()
    rates["chosen"] = False
    rates.loc[rates.groupby(["model", "scope"]).mean_macro_f1.idxmax(), "chosen"] = True
    rates.to_csv(OUT / "rate_sensitivity.csv", index=False)
    print(rates.to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rescore(metadata())
