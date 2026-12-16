"""`aic fetch-seeds`: download the code setting's repositories, pinned and checked.

Each code seed names a public GitHub repository, a commit, and the SHA-256 of
`git archive <commit>` at that commit. This clones each repository as a bare mirror into
the cache folder (no working tree; the harness clones from the mirror for every run),
then checks that the commit exists and that the archive hash matches, so a run can never
start from code other than what the paper's agents saw.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

from .harness.workspace import mirror_path
from .seeds import CodeSeed, load_code_seeds


def tarball_sha256(mirror: Path, sha: str) -> str:
    proc = subprocess.run(["git", "-C", str(mirror), "archive", sha],
                          capture_output=True, check=True)
    return hashlib.sha256(proc.stdout).hexdigest()


def verify(seed: CodeSeed, mirror: Path) -> tuple[bool, str]:
    """(ok, detail): the pinned commit exists in the mirror and its archive matches."""
    has = subprocess.run(["git", "-C", str(mirror), "cat-file", "-e", f"{seed.sha}^{{commit}}"],
                         capture_output=True)
    if has.returncode != 0:
        return False, f"commit {seed.sha[:12]} is not in the mirror"
    actual = tarball_sha256(mirror, seed.sha)
    if actual != seed.tarball_sha256:
        return False, (f"archive SHA-256 {actual[:16]}… does not match the seed's "
                       f"{seed.tarball_sha256[:16]}…")
    return True, f"{seed.sha[:12]} verified"


def fetch(seed_ids: list[str] | None = None, refresh: bool = False, out=print) -> int:
    seeds = load_code_seeds()
    chosen = [seeds[s] for s in seed_ids] if seed_ids else list(seeds.values())
    failures = 0
    for seed in chosen:
        mirror = mirror_path(seed.seed_id)
        if mirror.exists() and refresh:
            shutil.rmtree(mirror)
        if not mirror.exists():
            mirror.parent.mkdir(parents=True, exist_ok=True)
            out(f"  {seed.seed_id}  cloning {seed.url} ...")
            proc = subprocess.run(["git", "clone", "--quiet", "--mirror", seed.url, str(mirror)],
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                failures += 1
                out(f"  {seed.seed_id}  FAILED to clone: {proc.stderr.strip()[:200]}")
                shutil.rmtree(mirror, ignore_errors=True)
                continue
        ok, detail = verify(seed, mirror)
        failures += not ok
        out(f"  {seed.seed_id}  {'ok  ' if ok else 'FAIL'}  {seed.name}: {detail}")
    out(f"\n{len(chosen) - failures}/{len(chosen)} seeds ready in {mirror_path('x').parent}")
    return 0 if failures == 0 else 1
