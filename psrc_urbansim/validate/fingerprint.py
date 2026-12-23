"""Content hashes of HDF5 tables, used to tell whether two runs are comparable."""
import hashlib

import numpy as np
import pandas as pd


def hash_values(values):
    """Order-sensitive content hash of a Series or Index."""
    series = pd.Series(np.asarray(values))
    try:
        hashed = pd.util.hash_pandas_object(series, index=False)
    except TypeError:  # mixed-type object column
        hashed = pd.util.hash_pandas_object(series.astype(str), index=False)
    return hashlib.sha256(hashed.values.tobytes()).hexdigest()[:16]


def hash_table(df):
    """Hash per column plus one for the index. Column order is ignored, row order is not."""
    hashes = {str(c): hash_values(df[c]) for c in sorted(df.columns, key=str)}
    index = df.index
    for i in range(index.nlevels):
        hashes[f"<index {i}>"] = hash_values(index.get_level_values(i))
    return hashes


def hash_store(path, prefixes=None):
    """Return {table key: {column: hash}}, optionally only for keys under given prefixes."""
    with pd.HDFStore(path, mode="r") as store:
        keys = sorted(k.lstrip("/") for k in store.keys())
        if prefixes is not None:
            keys = [k for k in keys if k.split("/")[0] in prefixes]
        return {k: hash_table(store[k]) for k in keys}


def diff_hashes(old, new):
    """Describe differences between two hash_store() results, one line per table."""
    lines = []
    for table in sorted(set(old) | set(new)):
        if table not in new:
            lines.append(f"{table}: removed")
        elif table not in old:
            lines.append(f"{table}: added")
        elif old[table] != new[table]:
            a, b = old[table], new[table]
            columns = [c for c in sorted(set(a) | set(b)) if a.get(c) != b.get(c)]
            lines.append(f"{table}: {', '.join(columns)}")
    return lines
