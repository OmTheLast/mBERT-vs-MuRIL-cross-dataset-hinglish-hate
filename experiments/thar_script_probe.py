"""Exploratory paired script conversion on frozen THAR fits; no refitting."""
import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from final_evaluation import (LOCK, LOCAL, OUT, MODELS, FINAL_SEEDS, checkpoint,
                              contrast, digest, heldout, predict, read_or_score, validated)
from paired_macro_f1 import macro_f1

REVISION = "d9399ad9426d6e78ffd9a6b1792adb91e480776c"
PROBE = LOCAL.parent / "script_probe"
LATIN = r"[A-Za-z]+"
DEV = r"[\u0900-\u0963\u0971-\u097f]+"


class Converter:
    def __init__(self, to_latin):
        repo = Path(snapshot_download("wasi-master/indicxlit-onnx", revision=REVISION,
                                      local_files_only=True))
        prefix = "indicxlit-latin" if to_latin else "indicxlit"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        def load(part):
            return ort.InferenceSession(str(repo / f"{prefix}-{part}.int8.onnx"),
                                        opts, providers=["CPUExecutionProvider"])
        self.encoder, self.decoder = load("encoder"), load("decoder")
        vocab = (repo / f"{prefix}-vocab.txt").read_text().splitlines()
        src, self.tgt = ([s.split("\t")[1] for s in vocab if s.startswith(key+"\t")]
                         for key in ("s", "t"))
        self.ids = {s: i for i, s in enumerate(src)}
        self.pattern = DEV if to_latin else LATIN
        self.target = LATIN if to_latin else DEV

    @lru_cache(maxsize=None)
    def convert(self, word, start=2):
        chars = word.lower()
        if len(chars) > 50 or any(c not in self.ids for c in chars):
            return word
        src = [self.ids["__hi__"], *[self.ids[c] for c in chars], 2]
        k, v = self.encoder.run(None, {"src": np.array([src], dtype=np.int64)})
        keys = values = np.empty((6, 1, 4, 0, 64), dtype=np.float32)
        token = 2
        output = ""
        for pos in range(start, start+min(60, 3*len(chars)+6)):
            scores, keys, values = self.decoder.run(None, dict(
                token=np.array([[token]], dtype=np.int64), pos=np.array([pos], dtype=np.int64),
                self_k=keys, self_v=values, cross_k=k, cross_v=v))
            token = int(scores[0].argmax())
            if token == 2:
                return output if re.fullmatch(self.target, output) else word
            output += self.tgt[token]
        return word


def check():
    for latin, sample in [(True, "भारत पानी किताब नमस्ते घर दोस्त भाषा दुनिया"),
                          (False, "bharat paani kitaab namaste ghar dost bhasha duniya")]:
        engine = Converter(latin)
        print(sample, [engine.convert(w) for w in sample.split()])


def run():
    torch.set_num_threads(6)
    test = heldout("THAR")
    hashes = json.loads((LOCAL / "complete.json").read_text())
    lock = pd.read_csv(LOCK)
    assert digest(LOCK) == json.loads((LOCAL / "start.json").read_text())["lock"]
    PROBE.mkdir(exist_ok=True)
    summaries, counts = [], []
    for latin, script, size in [(True, "devanagari_only", 327), (False, "latin_only", 1331)]:
        subset = test[test.script == script].reset_index(drop=True)
        assert len(subset) == size
        engine = Converter(latin)
        words = [w for text in subset.text for w in re.findall(engine.pattern, text)]
        changed = sum(engine.convert(w) != w for w in words)
        converted = [re.sub(engine.pattern, lambda m: engine.convert(m[0]), t) for t in subset.text]
        counts.append(dict(source=script, rows=size, changed_rows=int((subset.text != converted).sum()),
                           words=len(words), changed_words=changed))
        subset[["row"]].assign(converted=converted).to_csv(PROBE / f"{script}.csv", index=False)
        print(counts[-1], flush=True)
        for model in MODELS:
            before, after = [], []
            for seed in FINAL_SEEDS:
                row = lock[(lock.dataset == "THAR") & (lock.model == model) &
                           (lock.seed == seed)].iloc[0]
                ckpt = checkpoint(row)
                assert digest(ckpt/"model.safetensors") == row.weights
                path = LOCAL / f"THAR_{model}_{seed}.csv"
                assert hashes[path.name] == digest(path)
                original = validated(pd.read_csv(path), test)
                before.append(original.loc[test.script == script, "pred"].to_numpy())
                new = read_or_score(PROBE / f"{script}_{model}_{seed}.csv", subset,
                                    lambda: predict(ckpt, converted))
                after.append(new.pred.to_numpy())
            tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
            def over_limit(texts):
                return sum(len(ids)>256 for ids in tok(texts, verbose=False)["input_ids"])
            y = subset.label.to_numpy()
            a, b = np.stack(before), np.stack(after)
            summaries.append(dict(**contrast(script, y, b, a, "converted_minus_original"),
                                  model=model, original=macro_f1(y, a).mean(),
                                  converted=macro_f1(y, b).mean(), flip_rate=(a != b).mean(),
                                  original_over256=over_limit(subset.text.tolist()),
                                  converted_over256=over_limit(converted)))
    pd.DataFrame(counts).to_csv(OUT / "thar_conversion_coverage.csv", index=False)
    result = pd.DataFrame(summaries)
    result.to_csv(OUT / "thar_script_contrast.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    run() if parser.parse_args().run else check()
