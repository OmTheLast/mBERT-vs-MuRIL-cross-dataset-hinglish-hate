"""Check the frozen source subset. No test text or test predictions required."""
import pandas as pd

from matched_v2 import LOCK, TSV, development, membership, membership_table


if __name__ == "__main__":
    full, path = membership("Kaggle")
    subset, _ = membership(TSV)
    table = membership_table(subset)
    assert table.rows.tolist() == [3171, 684, 673]
    removed = full[~full.row.isin(subset.row)]
    assert removed.split.value_counts().to_dict() == {"train": 143, "val": 25, "test": 38}
    assert pd.read_csv(path, usecols=["source"]).iloc[removed.row].source.eq("profanity_list").all()
    assert subset.row.is_unique and removed.row.is_unique and len(full) == len(subset) + len(removed)
    if not LOCK.exists():
        table.to_csv(LOCK, index=False, mode="x")
    pd.testing.assert_frame_equal(table, pd.read_csv(LOCK))
    for retained, original in zip(development(TSV), development("Kaggle")):
        pd.testing.assert_frame_equal(retained, original[original.row.isin(subset.row)].reset_index(drop=True))
    print(table.to_string(index=False))
