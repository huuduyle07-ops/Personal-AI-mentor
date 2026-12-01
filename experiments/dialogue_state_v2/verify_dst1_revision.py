"""Check the audited Git revision against the byte-level DST.1 freeze."""

import argparse
import io
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiments.dialogue_state_v2.audit_replay import HERE, ROOT, checked_archive, digest

BUNDLE = HERE / "dst1-audited.bundle"
TAG = "refs/tags/dst1-audited"
REVISION = "540b6ff01943ab5cca1cf9995499977fd9273873"


def git(*args, gitdir=None, env=None):
    command = ["git"]
    if gitdir is not None:
        command.extend(("--git-dir", str(gitdir)))
    return subprocess.check_output([*command, *args], cwd=ROOT, env=env)


def verify(check_worktree):
    manifest, _ = checked_archive()
    source_gitdir = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir").decode().strip())
    env = dict(os.environ, GIT_ALTERNATE_OBJECT_DIRECTORIES=str(source_gitdir / "objects"))
    frozen_files = manifest["file_sha256"]
    dst1_files = {path.removeprefix("dst1/"): expected for path, expected in frozen_files.items()
                  if path.startswith("dst1/")}
    stateless_files = {path.removeprefix("pre_dst/"): expected for path, expected in frozen_files.items()
                       if path.startswith("pre_dst/")}
    with TemporaryDirectory(prefix="pm-dst1-verify-") as directory:
        gitdir = Path(directory) / "git"
        git("init", "--bare", "--quiet", str(gitdir))
        git("bundle", "verify", str(BUNDLE), gitdir=gitdir, env=env)
        git("fetch", "--quiet", "--no-tags", str(BUNDLE), f"{TAG}:{TAG}", gitdir=gitdir, env=env)
        revision = git("rev-parse", f"{TAG}^{{commit}}", gitdir=gitdir, env=env).decode().strip()
        parents = git("rev-list", "--parents", "-n", "1", revision, gitdir=gitdir, env=env).decode().split()
        if parents != [REVISION, manifest["develop_head"]]:
            raise ValueError(f"Unexpected DST.1 revision or parent: {parents}")

        changed = git("diff-tree", "--no-commit-id", "-r", "--name-only", "-z", parents[1], revision,
                      gitdir=gitdir, env=env).decode().rstrip("\0").split("\0")
        if extra := set(changed).difference(dst1_files):
            raise ValueError(f"Paths outside the freeze changed: {sorted(extra)}")

        for path, expected in dst1_files.items():
            blob = git("cat-file", "blob", f"{revision}:{path}", gitdir=gitdir, env=env)
            if digest(blob) != expected:
                raise ValueError(f"Git blob hash mismatch for dst1/{path}")
            if check_worktree and digest((ROOT / path).read_bytes()) != expected:
                raise ValueError(f"Working-tree hash mismatch for {path}")

        # Capture used Git archive with Windows CRLF conversion for the pre-DST source.
        data = git("-c", "core.autocrlf=true", "archive", "--format=zip", manifest["stateless_commit"], "--",
                   *stateless_files, gitdir=gitdir, env=env)
        with ZipFile(io.BytesIO(data)) as archive:
            for path, expected in stateless_files.items():
                if digest(archive.read(path)) != expected:
                    raise ValueError(f"Git archive hash mismatch for pre_dst/{path}")

    print(f"Verified {revision} with parent {manifest['develop_head']}")
    print(f"Verified {len(dst1_files)} DST.1 Git blobs and {len(stateless_files)} pre-DST Git archive entries")
    if check_worktree:
        print(f"Verified {len(dst1_files)} frozen DST.1 files in the current working tree")
    print(f"Bundle SHA-256 {digest(BUNDLE.read_bytes())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", action="store_true", help="Also verify the current DST.1 working-tree files")
    verify(parser.parse_args().worktree)
