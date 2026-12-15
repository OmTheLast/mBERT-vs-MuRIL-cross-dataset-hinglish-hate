"""Fit the two reference classifiers on frozen training rows; score validation only."""
import argparse

import pandas as pd

from matched_v2 import FILES, ROOT, RUNS, TSV, development
from run_cross_dataset_baselines import make_models, compute_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv-only", action="store_true")
    args = parser.parse_args()
    out = ROOT / "results/matched_v2"
    out.mkdir(parents=True, exist_ok=True)
    local = RUNS / "baselines"
    local.mkdir(parents=True, exist_ok=True)
    results = []
    for dataset in ([TSV] if args.tsv_only else FILES):
        train, val = development(dataset)
        for name, model in make_models().items():
            model.set_params(classifier__random_state=101)
            model.fit(train.text, train.label)
            predictions = model.predict(val.text)
            val[["row", "label"]].assign(pred=predictions).to_csv(
                local / f"{dataset}_{name}_validation.csv", index=False)
            results.append(dict(dataset=dataset, model=name, train_rows=len(train),
                                validation_rows=len(val), **compute_metrics(val.label, predictions)))
    table = pd.DataFrame(results)
    table.to_csv(out / ("kaggletsv_baseline_validation.csv" if args.tsv_only
                        else "baseline_validation.csv"), index=False)
    print(table[["dataset", "model", "f1_macro", "recall_positive"]].to_string(index=False))


if __name__ == "__main__":
    main()
