"""Descriptive word and context contrasts on retained tuning weights, no fitting."""
import argparse
import json
import math

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from matched_v2 import (DATA, FILES, RUNS, SEEDS, MODEL_CHECKPOINTS, REVISIONS, TSV, ROOT,
                        development, snapshot_download)
from source_audit import LIST, OUT


ENGLISH = "table school hello water book train garden pencil chair window music paper morning bread door notebook river flower kitchen library"
HINDI = "chai paani namaste dost ghar khana kitab subah shaam kitaab roti phool baarish sadak gaana kapda kamra mausam chhat ped"
FRAMES = {"alone": "{}", "repeat": "{0} {0}", "english": "the word is {}",
          "hinglish": "ye shabd {} dictionary mein hai"}


@torch.inference_mode()
def predict(checkpoint, texts, base):
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokens = tok(texts)["input_ids"]
    assert tokens == base(texts)["input_ids"]
    assert len({tuple(ids) for ids in tokens[::len(FRAMES)]}) == 65
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).eval()
    scores = []
    for start in range(0, len(texts), 16):
        inputs = tok(texts[start:start+16], padding=True, truncation=True, max_length=256,
                     return_tensors="pt")
        scores.extend(model(**inputs).logits.softmax(-1)[:, 1].tolist())
    # Check the same isolated words one at a time with no batch padding.
    for i in range(0, len(texts), len(FRAMES)):
        inputs = tok(texts[i], return_tensors="pt")
        assert model(**inputs).logits.argmax().item() == int(scores[i] > .5)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv-only", action="store_true")
    parser.add_argument("--mbert-3e", action="store_true",
                        help="Additional matched check at the TSV-selected mBERT rate")
    args = parser.parse_args()
    dataset = TSV if args.tsv_only else "Kaggle"
    torch.set_num_threads(4)
    train, val = development(dataset)
    _, full_val = development("Kaggle")
    lists = pd.read_csv(DATA / FILES["Kaggle"],
                        keep_default_na=False).iloc[full_val.row]
    if args.tsv_only:
        assert set(val.row).isdisjoint(lists.index[lists.source == LIST])
    words = {"english_control": ENGLISH.split(), "hindi_control": HINDI.split(),
             "validation_list": lists.loc[lists.source == LIST, "text"].tolist()}
    assert [len(v) for v in words.values()] == [20, 20, 25]
    assert len(set(sum(words.values(), []))) == 65
    assert not set(ENGLISH.split() + HINDI.split()).intersection(train.text.str.strip().str.casefold())
    cases = [(group, word, frame, template.format(word)) for group, items in words.items()
             for word in items for frame, template in FRAMES.items()]
    local = RUNS / "source_audit_v2"
    local.mkdir(exist_ok=True)
    output = ROOT / "results/matched_v2/kaggletsv_word_probes.csv" if args.tsv_only else OUT / "word_probes.csv"
    settings = [("muril", 1e-5), ("muril", 5e-5), ("muril", 3e-5), ("mbert", 1e-5)]
    if args.mbert_3e:
        settings = [("mbert", 3e-5)]
        output = ROOT / f"results/matched_v2/{dataset.lower()}_mbert3e_probes.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    results = []
    for name, rate in settings:
        snapshot = snapshot_download(MODEL_CHECKPOINTS[name], revision=REVISIONS[name],
                                     local_files_only=True)
        base = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        for seed in SEEDS:
            run = RUNS / f"{dataset}_{name}_lr{rate:g}_seed{seed}"
            step = json.loads((run / "finished.json").read_text())["best_step"]
            checkpoint = run / f"checkpoint-{step}"
            probe = pd.DataFrame(cases, columns=["group", "word", "frame", "text"])
            probe["score"] = predict(checkpoint, probe.text.tolist(), base)
            probe["flag"] = probe.score.gt(.5).astype(int)
            saved = pd.read_csv(run / "selected_validation_after_4.csv")
            assert saved.row.tolist() == val.row.tolist()
            if not args.tsv_only:
                expected = saved.loc[lists.source.to_numpy() == LIST, "pred"]
                observed = probe.loc[(probe.group == "validation_list") & (probe.frame == "alone"), "flag"]
                assert observed.tolist() == expected.tolist()
            probe.to_csv(local / f"{run.name}_selected.csv", index=False)
            for (group, frame), g in probe.groupby(["group", "frame"]):
                results.append(dict(model=name, learning_rate=rate, seed=seed,
                                    selected_epoch=step//math.ceil(len(train)/16), group=group, frame=frame, rows=len(g),
                                    flagged=g.flag.sum(), min_score=g.score.min(), max_score=g.score.max()))
    summary = pd.DataFrame(results)
    summary.to_csv(output, index=False)
    print(summary.pivot(index=["model", "learning_rate", "seed", "selected_epoch", "group"],
                        columns="frame", values="flagged").to_string())


if __name__ == "__main__":
    main()
