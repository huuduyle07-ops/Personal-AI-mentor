"""Freeze and replay the DST.1 sources with synthetic stores and Discord delivery."""

import argparse
import hashlib
import io
import json
import os
import platform
import sqlite3
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = HERE / "dst1-baseline.zip"
MANIFEST = HERE / "DST1_FREEZE.json"
HISTORICAL = Path("experiments/dialogue_state")
REGRESSIONS = HERE / "known_regressions.json"
PROBE = HERE / "audit_probe.py"
GIT_BASELINE = "7a8bb6d0b4620dcbeb2e55a7de89a816c43f7e68"
EVALUATOR_ENTRY = """
import runpy
import sys
from pathlib import Path
script = sys.argv.pop(1)
sys.argv[0] = script
sys.path.insert(0, str(Path(script).parent))
runpy.run_path(script, run_name='__main__')
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, sort_keys=True)
        output.write("\n")


def capture():
    if ARCHIVE.exists() or MANIFEST.exists():
        raise SystemExit("The freeze already exists. Keep the original archive and manifest.")
    head = git("rev-parse", "HEAD").decode().strip()
    branch = git("branch", "--show-current").decode().strip()
    if branch != "develop" or head != GIT_BASELINE:
        raise SystemExit("Run capture on the audited develop worktree at the recorded base commit.")
    files = [*ROOT.glob("*.py"), *ROOT.glob("tests/*.py"), *ROOT.glob("experiments/router/*.ipynb")]
    files.extend(ROOT / name for name in (
        "AGENT.md", "README.md", "pyproject.toml", "uv.lock", ".python-version", ".github/workflows/ci.yml",
        "experiments/__init__.py", "models/recall_model.json", "vocab/korean_basic.csv",
    ))
    files.extend(ROOT / HISTORICAL / name for name in (
        "README.md", "REPORT.md", "comparison.ipynb", "evaluate.py", "results.json", "scenarios.py",
    ))
    contents = {f"dst1/{path.relative_to(ROOT).as_posix()}": path.read_bytes() for path in files}
    stateless_paths = git("ls-tree", "--name-only", GIT_BASELINE).decode().splitlines()
    stateless_zip = git("archive", "--format=zip", GIT_BASELINE, "--",
                        *(path for path in stateless_paths if path.endswith(".py")), "vocab", "models")
    with ZipFile(io.BytesIO(stateless_zip)) as stateless:
        for entry in stateless.infolist():
            if not entry.is_dir():
                contents[f"pre_dst/{entry.filename}"] = stateless.read(entry)

    hashes = {name: digest(data) for name, data in sorted(contents.items())}
    with ZipFile(ARCHIVE, "x", ZIP_DEFLATED) as archive:
        for name in hashes:
            archive.writestr(name, contents[name])
    status = git("status", "--porcelain=v1", "--untracked-files=all", "--", ".",
                 ":(exclude)experiments/dialogue_state_v2").decode().splitlines()
    write_json(MANIFEST, {
        "schema_version": 1,
        "develop_head": head,
        "branch": branch,
        "stateless_commit": GIT_BASELINE,
        "dst1_revision_kind": "uncommitted working-tree snapshot over develop_head",
        "worktree_status_at_capture": status,
        "archive_sha256": digest(ARCHIVE.read_bytes()),
        "file_sha256": hashes,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "sqlite": sqlite3.sqlite_version,
            "installed_distributions": {dist.metadata["Name"]: dist.version for dist in distributions()},
        },
        "historical_configuration": {
            "simulated_user": 101, "initial_goal_minutes": 30, "ollama_enabled": False,
            "per_conversation_database": "temporary SQLite", "initial_b_and_c_time": "2026-11-29T23:15:00+09:00",
            "a_clock": "wall clock in legacy Recovery; delivery day still simulated", "repeats": 3,
            "historical_runtime": "report identifies local Windows; no exact original runtime or DST.1 revision recorded",
        },
    })


def checked_archive():
    manifest = json.loads(MANIFEST.read_bytes())
    data = ARCHIVE.read_bytes()
    if digest(data) != manifest["archive_sha256"]:
        raise ValueError("Frozen archive hash mismatch")
    with ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        hashes = {name: digest(archive.read(name)) for name in names}
        if len(names) != len(hashes) or hashes != manifest["file_sha256"]:
            raise ValueError("Frozen file manifest mismatch")
    return manifest, data


def run_python(cwd, *args, capture_output=False):
    env = dict(os.environ)
    for key in ("DISCORD_TOKEN", "DISCORD_BOT_TOKEN", "DISCORD_GUILD_ID", "GUILD_ID", "ALLOWED_USER_ID",
                "DATABASE_PATH", "MIDDAY_CHECKIN", "EVENING_REVIEW", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        env.pop(key, None)
    for key in list(env):
        if key.startswith("OLLAMA_"):
            del env[key]
    env.update(OLLAMA_ENABLED="false", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", TZ="Asia/Seoul")
    command = [sys.executable, "-I", "-B", "-X", "utf8", *map(str, args)]
    try:
        return subprocess.run(command, cwd=cwd, env=env, check=True, capture_output=capture_output)
    except subprocess.CalledProcessError as error:
        if error.stderr:
            print(error.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        raise


def historical_replay(dst1, pre_dst):
    evaluator = dst1 / HISTORICAL / "evaluate.py"
    historical = json.loads((dst1 / HISTORICAL / "results.json").read_bytes())
    repeats = historical["repeats"]
    results = {}
    for variant, source in (("A", pre_dst), ("B", dst1), ("C", dst1)):
        run = run_python(source, "-c", EVALUATOR_ENTRY, evaluator, "--variant", variant, "--source", source,
                         "--repeats", repeats, capture_output=True)
        result = json.loads(run.stdout)
        original = historical["variants"][variant]
        differences = [key for key in sorted(result["cases"] | original["cases"])
                       if result["cases"].get(key) != original["cases"].get(key)]
        results[variant] = {"metrics": result["metrics"], "cases_differing_from_original": differences}
    return {"repeats": repeats, "variants": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "verify", "test", "replay"))
    parser.add_argument("--output", type=Path, help="Write fresh replay results to a new file")
    args = parser.parse_args()
    if args.action == "capture":
        capture()
    manifest, data = checked_archive()
    if args.action in {"capture", "verify"}:
        print(f"Verified {len(manifest['file_sha256'])} files in {ARCHIVE.name}")
        return
    if args.action == "replay" and (args.output is None or args.output.exists()):
        parser.error("replay needs a new --output path")
    with TemporaryDirectory(prefix="pm-dst2a-freeze-") as temp:
        with ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(temp)
        dst1, pre_dst = (Path(temp) / name for name in ("dst1", "pre_dst"))
        if args.action == "test":
            run_python(dst1, "-m", "pytest", "tests/", "-q", "-rs", "-p", "no:cacheprovider")
        else:
            historic = historical_replay(dst1, pre_dst)
            probes = run_python(dst1, PROBE, dst1, REGRESSIONS, capture_output=True)
            write_json(args.output, {
                "archive_sha256": manifest["archive_sha256"],
                "replay_runtime_matches_freeze": (
                    sys.version == manifest["runtime"]["python"]
                    and sqlite3.sqlite_version == manifest["runtime"]["sqlite"]
                    and {dist.metadata["Name"]: dist.version for dist in distributions()}
                    == manifest["runtime"]["installed_distributions"]
                ),
                "known_regressions_sha256": digest(REGRESSIONS.read_bytes()),
                "probe_source_sha256": digest(PROBE.read_bytes()),
                "historical_replay": historic,
                **json.loads(probes.stdout),
            })


if __name__ == "__main__":
    main()
