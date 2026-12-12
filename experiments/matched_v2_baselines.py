"""Fit the two reference classifiers on frozen training rows; score validation only."""
import pandas as pd

from matched_v2 import FILES, ROOT, RUNS, development
from run_cross_dataset_baselines import make_models, compute_metrics


def main():
    out = ROOT / "results/matched_v2"
    out.mkdir(parents=True, exist_ok=True)
    local = RUNS / "baselines"
    local.mkdir(parents=True, exist_ok=True)
    results = []
    for dataset in FILES:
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
    table.to_csv(out / "baseline_validation.csv", index=False)
    print(table[["dataset", "model", "f1_macro", "recall_positive"]].to_string(index=False))


if __name__ == "__main__":
    main()
