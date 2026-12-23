"""Compare a candidate run with a reference run."""
import itertools
import json
from pathlib import Path

import pandas as pd

from psrc_urbansim.validate.fingerprint import diff_hashes

# Smallest difference that can fail, by geography. A difference is the share of the total
# that would have to move between places to turn one result into the other.
MIN_TOLERANCE = {"region": 0.005, "county": 0.01, "city": 0.02, "zone": 0.05}
# How far a candidate may exceed the variation between the reference's own seeds.
NOISE_FACTOR = 1.5
# Measures whose regional total is below this in both runs are too small to judge.
MIN_TOTAL = 100


class NotComparable(Exception):
    pass


def load_run(path):
    path = Path(path)
    if not (path / "manifest.json").exists():
        raise NotComparable(f"{path} is not a finished run (no manifest.json)")
    return json.loads((path / "manifest.json").read_text())


def check_comparable(reference, candidate, allow_different_inputs=False):
    """Runs on different inputs or years say nothing about the code, so refuse them."""
    if reference["years"] != candidate["years"]:
        raise NotComparable(f"Different years: {reference['years']} and {candidate['years']}")
    changed = diff_hashes(reference["inputs"], candidate["inputs"])
    if changed and not allow_different_inputs:
        raise NotComparable(
            "The runs used different input data. Create a new reference run with the current "
            "data and the old code. Changed tables:\n  " + "\n  ".join(changed))
    return changed


def compare_exact(reference_dir, candidate_dir, seeds):
    """List output tables that are not identical, for each seed."""
    lines = []
    for seed in seeds:
        old, new = (json.loads((Path(d) / f"seed_{seed}" / "tables.json").read_text())
                    for d in (reference_dir, candidate_dir))
        lines.extend(f"seed {seed}: {line}" for line in diff_hashes(old, new))
    return lines


def difference(a, b):
    """Difference by year, geography and measure between two summaries (0 = same)."""
    keys = ["year", "geography", "measure"]
    merged = a.merge(b, on=keys + ["id"], how="outer", suffixes=("_a", "_b")).fillna(0)
    merged["gap"] = (merged.value_a - merged.value_b).abs()
    totals = merged.groupby(keys)[["gap", "value_a", "value_b"]].sum()
    size = totals[["value_a", "value_b"]].abs().max(axis=1)
    # At sub-regional level each misplaced unit is counted twice: once missing, once extra.
    halve = totals.index.get_level_values("geography").map(lambda g: 1 if g == "region" else 2)
    result = totals.gap / halve / size.where(size > 0, 1)
    return result.where(size >= MIN_TOTAL, 0.0)


def compare_statistical(reference_summaries, candidate_summaries):
    """Compare lists of summaries (one per seed). Returns one row per year, geography, measure."""
    pairs = [difference(r, c) for r in reference_summaries for c in candidate_summaries]
    result = pd.concat(pairs, axis=1).fillna(0).median(axis=1).rename("difference").to_frame()
    noise = [difference(a, b) for a, b in itertools.combinations(reference_summaries, 2)]
    result["seed_noise"] = pd.concat(noise, axis=1).max(axis=1) if noise else 0.0
    result["seed_noise"] = result.seed_noise.fillna(0)
    floor = result.index.get_level_values("geography").map(MIN_TOLERANCE)
    result["tolerance"] = (result.seed_noise * NOISE_FACTOR).clip(lower=pd.Series(floor, result.index))
    result["ok"] = result.difference <= result.tolerance
    return result.reset_index()


def load_summaries(run_dir, seeds):
    return [pd.read_csv(Path(run_dir) / f"seed_{s}" / "summary.csv") for s in seeds]
