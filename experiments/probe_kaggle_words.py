"""Descriptive word and context contrasts on retained tuning weights, no fitting."""
import json

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from matched_v2 import (DATA, FILES, RUNS, SEEDS, MODEL_CHECKPOINTS, REVISIONS,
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
    torch.set_num_threads(4)
    train, val = development("Kaggle")
    lists = pd.read_csv(DATA / FILES["Kaggle"],
                        keep_default_na=False).iloc[val.row]
    words = {"english_control": ENGLISH.split(), "hindi_control": HINDI.split(),
             "validation_list": lists.loc[lists.source == LIST, "text"].tolist()}
    assert [len(v) for v in words.values()] == [20, 20, 25]
    assert len(set(sum(words.values(), []))) == 65
    assert not set(ENGLISH.split() + HINDI.split()).intersection(train.text.str.strip().str.casefold())
    cases = [(group, word, frame, template.format(word)) for group, items in words.items()
             for word in items for frame, template in FRAMES.items()]
    local = RUNS / "source_audit_v2"
    local.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True, parents=True)
    results = []
    for name, rate in (("muril", 1e-5), ("muril", 5e-5), ("muril", 3e-5), ("mbert", 1e-5)):
        snapshot = snapshot_download(MODEL_CHECKPOINTS[name], revision=REVISIONS[name],
                                     local_files_only=True)
        base = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        for seed in SEEDS:
            run = RUNS / f"Kaggle_{name}_lr{rate:g}_seed{seed}"
            step = json.loads((run / "finished.json").read_text())["best_step"]
            checkpoint = run / f"checkpoint-{step}"
            probe = pd.DataFrame(cases, columns=["group", "word", "frame", "text"])
            probe["score"] = predict(checkpoint, probe.text.tolist(), base)
            probe["flag"] = probe.score.gt(.5).astype(int)
            saved = pd.read_csv(run / "selected_validation_after_4.csv")
            assert saved.row.tolist() == val.row.tolist()
            expected = saved.loc[lists.source.to_numpy() == LIST, "pred"]
            observed = probe.loc[(probe.group == "validation_list") & (probe.frame == "alone"), "flag"]
            assert observed.tolist() == expected.tolist()
            probe.to_csv(local / f"{run.name}_selected.csv", index=False)
            for (group, frame), g in probe.groupby(["group", "frame"]):
                results.append(dict(model=name, learning_rate=rate, seed=seed,
                                    selected_epoch=step//208, group=group, frame=frame, rows=len(g),
                                    flagged=g.flag.sum(), min_score=g.score.min(), max_score=g.score.max()))
    summary = pd.DataFrame(results)
    summary.to_csv(OUT / "word_probes.csv", index=False)
    print(summary.pivot(index=["model", "learning_rate", "seed", "selected_epoch", "group"],
                        columns="frame", values="flagged").to_string())


if __name__ == "__main__":
    main()
