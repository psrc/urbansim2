"""End-to-end tests on a small cut of the base-year file named in configs/settings.yaml.

Skipped when that file is not available (e.g. in CI, since the data is not in the repository).
"""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from psrc_urbansim.validate import compare as cmp
from psrc_urbansim.validate.reference import REPO, create_run, load_settings
from psrc_urbansim.validate.subset import create_subset

CONFIGS = REPO / "configs"
SETTINGS = load_settings(CONFIGS)
STORE = Path(SETTINGS["data_dir"]) / SETTINGS["store"]

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not STORE.exists(), reason=f"{STORE} not available")]


@pytest.fixture(scope="module")
def subset(tmp_path_factory):
    return create_subset(STORE, tmp_path_factory.mktemp("data"), share=0.02)


def test_simulation_is_complete_and_reproducible(subset, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(lambda name: create_run(CONFIGS, tmp_path / name, [1], 1, subset), "ab"))
    assert cmp.compare_exact(*runs, [1]) == []

    summary = pd.read_csv(runs[0] / "seed_1" / "summary.csv")
    region = summary[summary.geography == "region"].set_index("measure").value
    controls = pd.read_hdf(subset, "annual_household_control_totals")
    expected = controls.loc[SETTINGS["base_year"] + 1].total_number_of_households.sum()
    assert region["households"] == pytest.approx(expected, rel=0.001)
    assert region["unplaced_households"] == 0
    assert region["unplaced_jobs"] == 0
    assert region["persons_with_job"] > 0
    years = json.loads((runs[0] / "manifest.json").read_text())["years"]
    assert years == [SETTINGS["base_year"] + 1] * 2


@pytest.mark.parametrize("step, output", [("repmres_estimate", "repmrescoef.yaml"),
                                          ("repmnr_estimate", "repmnrcoef.yaml")])
def test_price_model_estimation(subset, tmp_path, step, output):
    """Only the price models: the others need the separate estimation data file."""
    import subprocess
    import sys
    from psrc_urbansim.validate.reference import child_env
    # Estimation overwrites the coefficient files, so work on a copy of the configs.
    configs = shutil.copytree(CONFIGS, tmp_path / "configs")
    (configs / output).unlink()
    settings = {**SETTINGS, "data_dir": str(subset.parent), "store": subset.name}
    (configs / "settings.yaml").write_text(yaml.safe_dump(settings))
    code = f"""
import orca, pandas as pd, yaml
import psrc_urbansim.src.models, psrc_urbansim.vars.variables_interactions, psrc_urbansim.vars.variables_generic
settings = yaml.safe_load(open(r"{configs / 'settings.yaml'}"))
orca.settings = settings
orca.add_injectable("settings", settings)
orca.add_injectable("store", pd.HDFStore(r"{subset}", mode="r"))
orca.add_injectable("configs_dir", r"{configs}")
orca.run(["{step}"])
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=child_env(),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    fitted = yaml.safe_load((configs / output).read_text())
    assert fitted["fitted"]
