# Reference runs

Tools to check whether a code change altered simulation results. Run them from the repository
root with the virtual environment active. Everything under `output/` is ignored by git.

Use `python -E`. It ignores `PYTHONPATH`, which on some PSRC machines points to an old Opus
checkout that hides the installed `urbansim`.

## Checking a change

1. With the **old** code, create a reference (5 years, seeds 1, 2 and 3):

       python -E -m psrc_urbansim.validate run output/validation/reference

2. With the **new** code, create a candidate the same way:

       python -E -m psrc_urbansim.validate run output/validation/candidate

3. Compare them. The exit code is 0 if they agree, 1 if not, 2 if they are not comparable.

       python -E -m psrc_urbansim.validate compare output/validation/reference output/validation/candidate

Add `--exact` for refactoring that must not change results: output tables have to be identical
for the same seed. One seed is enough for that (`--seeds 1`).

Without `--exact`, totals are compared by year for the region, counties, cities and zones. The
tolerance is 1.5 times the largest difference between the reference's own seeds, but at least the
values in `MIN_TOLERANCE` in `compare.py`. These numbers are starting points; adjust them there.

## When the input data changes

A reference is only valid for the data it was made from, so runs on different inputs are refused.

1. See what changed:

       python -E -m psrc_urbansim.validate diff-inputs data/old.h5 data/new.h5

2. Point `store` in `configs/settings.yaml` to the new file.
3. Create a new reference with the **old** code (e.g. from a git worktree of that commit),
   before continuing with code changes.

To see the effect of the new data itself, compare the two references with `--allow-different-inputs`.

## Quick runs

`subset` cuts a small file out of any base-year file, which `run` accepts with `--store`:

    python -E -m psrc_urbansim.validate subset data/psrc_base_year_2023_py3.h5 output/validation/subset
    python -E -m psrc_urbansim.validate run output/validation/quick --years 1 --seeds 1 --store output/validation/subset/subset_psrc_base_year_2023_py3.h5

Its results are only meaningful for comparing code, not as a forecast.

## Tests

    python -E -m pytest                  # everything
    python -E -m pytest -m "not slow"    # without the end-to-end tests
