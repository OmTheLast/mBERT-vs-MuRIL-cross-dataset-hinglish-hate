"""Paired row uncertainty for aligned model predictions. No dataset access."""
import numpy as np


def macro_f1(labels, predictions):
    """Binary macro F1 per seed, with zero for undefined class scores."""
    scores = []
    for cls in (0, 1):
        actual = labels == cls
        predicted = predictions == cls
        hits = (actual & predicted).sum(axis=-1)
        total = actual.sum(axis=-1) + predicted.sum(axis=-1)
        scores.append(np.divide(2 * hits, total, out=np.zeros_like(hits, dtype=float),
                                where=total != 0))
    return (scores[0] + scores[1]) / 2


def paired_gap(labels, mbert, muril, draws=10000):
    """Inputs: one label vector and two aligned seed-by-row prediction matrices."""
    y, a, b = map(np.asarray, (labels, mbert, muril))
    if (y.ndim != 1 or not len(y) or a.ndim != 2 or a.shape != b.shape
            or a.shape[1] != len(y) or a.shape[0] < 2 or draws < 1
            or not all(np.isin(x, [0, 1]).all() for x in (y, a, b))):
        raise ValueError("Expected aligned binary predictions for at least two seeds")
    scores = np.stack([macro_f1(y, a), macro_f1(y, b)])
    rng = np.random.default_rng(42)
    gaps = np.empty(draws)
    for i in range(draws):
        ix = rng.integers(0, len(y), size=len(y))
        gaps[i] = (macro_f1(y[ix], a[:, ix]) - macro_f1(y[ix], b[:, ix])).mean()
    return dict(means=scores.mean(axis=1).tolist(), seed_sd=scores.std(axis=1, ddof=1).tolist(),
                mbert_minus_muril=float((scores[0] - scores[1]).mean()),
                row_interval=np.quantile(gaps, [0.025, 0.975]).tolist())


if __name__ == "__main__":
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    a = rng.integers(0, 2, (5, 80))
    b = np.zeros_like(a)
    assert np.allclose(macro_f1(y, a), [f1_score(y, p, average="macro") for p in a])
    assert paired_gap(y, a, a)["row_interval"] == [0., 0.]
    forward, reverse = paired_gap(y, a, b), paired_gap(y, b, a)
    assert np.allclose(forward["row_interval"], -np.array(reverse["row_interval"])[::-1])
    assert forward["mbert_minus_muril"] == -reverse["mbert_minus_muril"]
    assert np.allclose(macro_f1(b[0], b), .5)
    print("Synthetic paired macro F1 checks passed.")
