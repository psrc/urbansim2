import os
import glob
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.util import find_spec
import pandas as pd
import orca
from pathlib import Path

timestr = pd.Timestamp.now().strftime("%Y-%m-%d")


def get_username():
     username = os.environ.get('USER') or os.environ.get('USERNAME') or os.getlogin()
     return username[:2].lower()


def create_run_dir(output_dir, prefix, run_name=None):
    """Create and return a new run folder, e.g. run_sim_20261223_jk_my-test.

    If the folder already exists, _1, _2, ... is appended. An existing folder
    is never reused, even when two runs start at the same moment.
    """
    base = "_".join([prefix, timestr, get_username()])
    slug = slugify(run_name)
    if slug:
        base += "_" + slug
    i = 0
    while True:
        run_dir = Path(output_dir) / (base if i == 0 else f"{base}_{i}")
        try:
            run_dir.mkdir(parents=True)
            return run_dir
        except FileExistsError:
            i += 1


def slugify(text, max_length=40):
    """Turn text into something safe to use in a folder name."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", text or "").strip("-._")
    return slug[:max_length].rstrip("-._")


def add_run_args(parser):
    parser.add_argument(
        "-c",
        "--configs_dir",
        type=str,
        metavar="PATH",
        help="path to configs dir",
    )


def add_model_run_args(parser):
    """Arguments for commands that start a model run."""
    add_run_args(parser)
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        help="short name for the run, added to the name of the run folder",
    )
    parser.add_argument(
        "-m",
        "--note",
        type=str,
        help="what this run is testing, saved in the run folder's README.md "
        "(you are asked for it if omitted)",
    )


def get_run_note(note=None):
    """Return the note, asking for it if it was not given on the command line."""
    if note is None and sys.stdin is not None and sys.stdin.isatty():
        try:
            note = input("What is this run testing? ")
        except EOFError:
            pass
    note = (note or "").strip()
    if not note:
        print("WARNING: starting a run without a note (use -m to add one)", file=sys.stderr)
    return note


def _git(folder, *args):
    """Return the output of a git command as bytes, or None if it fails."""
    try:
        result = subprocess.run(["git", "-C", str(folder), *args], capture_output=True)
    except OSError:
        return None
    return result.stdout if result.returncode == 0 else None


def _describe_code(run_dir):
    """Return README lines on the code version of this repo and urbansim.

    Uncommitted changes to tracked files are saved in run_dir as diff files.
    """
    folders = [Path(__file__).parent]
    spec = find_spec("urbansim")
    if spec is not None and spec.origin:
        folders.append(Path(spec.origin).parent)

    # A regular (not editable) urbansim install sits in this repo's .venv, so it
    # resolves to this repo and is listed only once.
    repos = []
    for folder in folders:
        root = _git(folder, "rev-parse", "--show-toplevel")
        if root is not None:
            root = Path(root.decode("utf-8", "replace").strip())
            if root not in repos:
                repos.append(root)
    if not repos:
        return ["Git information not available."]

    lines = []
    for root in repos:
        branch = (_git(root, "rev-parse", "--abbrev-ref", "HEAD") or b"unknown").decode("utf-8", "replace").strip()
        commit = (_git(root, "log", "-1", "--format=%h %s") or b"unknown").decode("utf-8", "replace").strip()
        lines.append(f"- **{root.name}:** branch `{branch}`, commit {commit}")
        status = (_git(root, "status", "--short") or b"").decode("utf-8", "replace").rstrip()
        if status:
            diff = _git(root, "diff", "--no-ext-diff", "--binary", "HEAD")
            saved = ""
            if diff:
                diff_file = f"uncommitted_{root.name}.diff"
                (run_dir / diff_file).write_bytes(diff)
                saved = f" (saved in `{diff_file}`; contents of untracked `??` files are not saved)"
            lines += ["", f"  Uncommitted changes{saved}:", "", "  ```"]
            lines += ["  " + line for line in status.splitlines()]
            lines += ["  ```", ""]
    return lines


def write_run_readme(run_dir, config, run_name=None, note=None):
    """Write README.md describing the run. Call before the model starts."""
    command = subprocess.list2cmdline([Path(sys.argv[0]).name] + sys.argv[1:])
    # The status line stays above the note, since track_run updates the first match.
    lines = [
        f"# {run_name or run_dir.name}",
        "",
        "- **Status:** running",
        f"- **Started:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Years:** {config['start_year']}-{config['end_year']}",
        f"- **Input store:** `{Path(config['data_dir']) / config['store']}`",
        "",
        "## What this run is testing",
        "",
        note or "(no note given)",
        "",
        "## Outcome",
        "",
        "(fill in after the run)",
        "",
        "## Command",
        "",
        "```",
        command,
        "```",
        "",
        "## Code",
        "",
        *_describe_code(run_dir),
        "",
        "The config files as they were at the start of the run are in `configs/`.",
        "",
    ]
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def copy_configs(configs_dir, run_dir):
    """Copy the top-level yaml files of configs_dir into the run folder."""
    dst = run_dir / "configs"
    dst.mkdir()
    for src in Path(configs_dir).glob("*.yaml"):
        shutil.copy2(src, dst / src.name)


def _set_run_status(run_dir, status):
    # Works on bytes, so that notes added while the run was going are kept as they are.
    readme = run_dir / "README.md"
    try:
        new_line = b"- **Status:** " + status.encode("utf-8")
        text = re.sub(rb"- \*\*Status:\*\* running", lambda _: new_line, readme.read_bytes(), count=1)
        readme.write_bytes(text)
    except OSError as e:
        print(f"WARNING: could not update {readme}: {e}", file=sys.stderr)


@contextmanager
def track_run(run_dir):
    """Record in the run's README.md how the enclosed code ended and how long it took."""
    start = time.time()

    def finish(status):
        minutes = int((time.time() - start) // 60)
        _set_run_status(run_dir, f"{status} at {time.strftime('%Y-%m-%d %H:%M:%S')} "
                                 f"after {minutes // 60}h {minutes % 60:02d}m")

    try:
        yield
    except KeyboardInterrupt:
        finish("interrupted")
        raise
    except BaseException as e:
        error = " ".join(f"{type(e).__name__}: {e}".split())[:300]
        finish(f"failed ({error})")
        raise
    finish("finished")


def resolve_config_paths(config, configs_dir):
    """Make data_dir and output_dir absolute (modifies and returns config).

    Relative paths are resolved against the parent of configs_dir, regardless
    of the current working directory. Absolute paths are kept as they are.
    """
    project_dir = Path(configs_dir).resolve().parent
    for key in ("data_dir", "output_dir"):
        config[key] = str((project_dir / config[key]).resolve())
    return config


def tables_in_base_year(config):
     h5store_path = Path(config['data_dir']) / config['store']
     h5store = pd.HDFStore(h5store_path, mode="r")
     store_table_names = orca.get_injectable('store_table_names_dict')
     return [t for t in orca.list_tables() if t in h5store or store_table_names.get(t, ' ') in h5store]


def find_latest_results(output_dir):
    """Find the most recent results*.h5 file across all run_* subdirectories."""
    pattern = str(Path(output_dir) / "run_*" / "results*.h5")
    h5_files = glob.glob(pattern)
    if not h5_files:
        raise FileNotFoundError(
            f"No results*.h5 files found in {output_dir}/run_*/. "
            "Specify 'store' in settings_indicators.yaml."
        )
    latest = max(h5_files, key=os.path.getmtime)
    return latest
