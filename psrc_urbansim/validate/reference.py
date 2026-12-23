"""Create reference runs: seeded simulations stamped with everything that produced them."""
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from psrc_urbansim.src.cli_utils import resolve_config_paths
from psrc_urbansim.validate.fingerprint import hash_store
from psrc_urbansim.validate.summary import summarize_results

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ["urbansim", "urbansim_defaults", "orca", "developer", "pylogit", "pandas", "numpy"]


def load_settings(configs_dir):
    with open(Path(configs_dir) / "settings.yaml") as f:
        return resolve_config_paths(yaml.safe_load(f), configs_dir)


def child_env():
    """Environment for the simulation subprocess.

    PYTHONPATH is dropped because it can shadow the installed urbansim (e.g. with an old
    Opus checkout). The hash seed is fixed because the order of string sets affects results.
    """
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUNBUFFERED"] = "1"  # keeps errors in order in console.txt
    return env


def file_hashes(*patterns):
    files = sorted(p for folder, pattern in patterns for p in Path(folder).glob(pattern))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in files}


def git(*args):
    result = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def describe_package(name):
    dist = importlib.metadata.distribution(name)
    source = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = source.get("vcs_info", {}).get("commit_id")
    return f"{dist.version} ({commit[:10]})" if commit else dist.version


def run_seed(settings, configs_dir, run_dir, seed):
    """Simulate with one seed and write its summary and table hashes into run_dir."""
    configs = run_dir / "configs"
    shutil.copytree(configs_dir, configs)
    with open(configs / "settings.yaml", "w") as f:
        yaml.safe_dump({**settings, "output_dir": str(run_dir / "output")}, f, sort_keys=False)

    started = time.time()
    with open(run_dir / "console.txt", "w") as console:
        code = subprocess.run(
            [sys.executable, "-m", "psrc_urbansim.validate.run_one", str(configs), str(seed)],
            env=child_env(), cwd=REPO, stdout=console, stderr=subprocess.STDOUT).returncode
    if code != 0:
        tail = "\n".join((run_dir / "console.txt").read_text(errors="replace").splitlines()[-15:])
        raise RuntimeError(f"Simulation with seed {seed} failed, see {run_dir}\n{tail}")

    minutes = round((time.time() - started) / 60, 1)
    results = next((run_dir / "output").glob("run_sim_*/results_sim_*.h5"))
    years = {str(y) for y in range(settings["start_year"], settings["end_year"] + 1)}
    summarize_results(results).to_csv(run_dir / "summary.csv", index=False)
    (run_dir / "tables.json").write_text(json.dumps(hash_store(results, years), indent=1))
    return minutes


def create_run(configs_dir, out_dir, seeds, years, store=None, parallel=1):
    """Run the simulation once per seed and write manifest.json into out_dir."""
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists; choose another name or delete it")
    settings = load_settings(configs_dir)
    if store is not None:
        store = Path(store).resolve()
        settings.update(data_dir=str(store.parent), store=store.name)
    # Start in the first year after the base year, where price residuals are computed.
    settings["start_year"] = settings["base_year"] + 1
    settings["end_year"] = settings["base_year"] + years
    data_dir = Path(settings["data_dir"])

    manifest = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_changes": (git("status", "--short") or "").splitlines(),
        "python": sys.version.split()[0],
        "packages": {p: describe_package(p) for p in PACKAGES},
        "years": [settings["start_year"], settings["end_year"]],
        "seeds": list(seeds),
        "store": str(data_dir / settings["store"]),
        "configs": file_hashes((configs_dir, "*.yaml"), (data_dir, "*.csv")),
        "inputs": hash_store(data_dir / settings["store"]),
    }
    out_dir.mkdir(parents=True)
    run_dirs = [out_dir / f"seed_{s}" for s in seeds]
    with ThreadPoolExecutor(parallel) as pool:
        minutes = pool.map(lambda args: run_seed(settings, configs_dir, *args), zip(run_dirs, seeds))
        manifest["minutes"] = list(minutes)
    # Written last: a folder without a manifest is an unfinished run.
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return out_dir
