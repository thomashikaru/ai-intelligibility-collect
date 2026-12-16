"""Workspace lifecycle for code runs: clone a seed repo, let an agent work in it, keep
the diff, throw the tree away.

Clones come from the local bare mirrors that `aic fetch-seeds` builds, never from the
network, so a run is reproducible and offline. The agent's changes are made on a branch
off the pinned SHA, which is what makes `workspace.diff` a clean statement of what it
did.

The diff is a by-product of the study: it is evidence that the agent really worked, and
input to quality checks. It is never analysed linguistically.

Two further things. **Dependencies are installed before the session**, because
the sandbox leaves the agent's shell with no network at all: a seed's `install_cmd` needs
PyPI or npm, and the agent cannot reach either, so the harness runs it first and hands the
resulting interpreter to the session through `PATH`. And the tree lives **outside
$HOME** (ai_intelligibility_collect.harness.sandbox.DEFAULT_WORKSPACE_ROOT) so the sandbox
policy can deny the whole home directory to the agent's file tools without having to
carve an exception out of it.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from ..paths import mirrors_dir as default_mirrors_dir

AGENT_BRANCH = "agent-work"
GIT_TIMEOUT_S = 300

# Build noise an agent inevitably creates by running the seed's own tests. Written to
# .git/info/exclude, which is local to the clone and therefore never shows up in the diff
# itself. Without this, `workspace.diff` is dominated by .pyc churn and the record of what
# the agent actually changed gets buried.
TRANSIENT_PATHS = (
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".ruff_cache/",
    ".mypy_cache/",
    ".coverage",
    "htmlcov/",
    "node_modules/",
    ".venv/",
    "*.egg-info/",
)

# The same patterns, for copying a template directory: anything matching never reaches the
# baseline commit, so it cannot show up as a modification later either.
COPY_IGNORE = shutil.ignore_patterns(
    "__pycache__", "*.pyc", "*.pyo", ".pytest_cache", ".ruff_cache", ".mypy_cache",
    ".coverage", "htmlcov", "node_modules", ".venv", "*.egg-info", ".git",
)

# A run must not be attributed to whoever happens to be logged in, and `git commit`
# refuses to run without an identity configured.
GIT_IDENTITY = ("-c", "user.email=harness@ai-intelligibility-collect.invalid", "-c", "user.name=aid-harness")


class WorkspaceError(RuntimeError):
    """The workspace could not be prepared or summarized."""


def _git(*args: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
    )
    if check and proc.returncode != 0:
        raise WorkspaceError(
            f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()[:400]}"
        )
    return proc


def _exclude_transient(repo: Path) -> None:
    """Add TRANSIENT_PATHS to this clone's .git/info/exclude.

    info/exclude is per-clone and untracked, so it shapes the diff without itself being
    part of it — unlike editing .gitignore, which would show up as an agent change.
    """
    exclude = repo / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    existing = exclude.read_text() if exclude.exists() else ""
    exclude.write_text(
        existing.rstrip("\n")
        + "\n\n# added by ai_intelligibility_collect.harness.workspace: agent-generated build noise\n"
        + "\n".join(TRANSIENT_PATHS)
        + "\n"
    )


def mirror_path(seed_id: str, mirrors_dir: Path | None = None) -> Path:
    return (mirrors_dir or default_mirrors_dir()) / f"{seed_id}.git"


@dataclass
class Workspace:
    """A checked-out seed repo the agent is about to work in."""

    path: Path
    seed_id: str
    base_sha: str
    source: Path

    def diff(self) -> str:
        """Everything the agent changed, relative to the pinned SHA.

        Untracked files are staged first so newly created files show up; without that a
        run whose only output was a new test file would look like it did nothing.
        """
        _git(*GIT_IDENTITY, "add", "-A", cwd=self.path)
        return _git("diff", "--cached", self.base_sha, cwd=self.path).stdout

    def diff_stat(self) -> str:
        _git(*GIT_IDENTITY, "add", "-A", cwd=self.path)
        return _git("diff", "--cached", "--stat", self.base_sha, cwd=self.path).stdout

    def is_clean(self) -> bool:
        return not self.diff().strip()

    def cleanup(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


def prepare_workspace(
    seed_id: str,
    dest: Path,
    base_sha: str,
    source: Path | None = None,
    mirrors_dir: Path | None = None,
) -> Workspace:
    """Clone `seed_id` at `base_sha` into `dest` on a fresh `agent-work` branch.

    `source` overrides the mirror lookup — used by the integration test, whose subject is
    the toy repo under tests/fixtures rather than a real seed.
    """
    origin = Path(source) if source is not None else mirror_path(seed_id, mirrors_dir)
    if not origin.exists():
        raise WorkspaceError(
            f"no local source for seed {seed_id!r} at {origin}; "
            "run `aic fetch-seeds` to download the seed repositories"
        )

    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    _git("clone", "--quiet", "--no-hardlinks", str(origin), str(dest))
    _exclude_transient(dest)
    _git("checkout", "--quiet", base_sha, cwd=dest)
    _git("checkout", "--quiet", "-b", AGENT_BRANCH, cwd=dest)
    resolved = _git("rev-parse", "HEAD", cwd=dest).stdout.strip()
    if not resolved.startswith(base_sha) and not base_sha.startswith(resolved):
        raise WorkspaceError(f"checkout ended up on {resolved}, expected {base_sha}")

    return Workspace(path=dest, seed_id=seed_id, base_sha=resolved, source=origin)


def restore_workspace_changes(workspace: Workspace, diff_text: str) -> None:
    """Re-apply a previously captured `workspace.diff` onto a fresh clone.

    The extension path for multi-session runs:
    a completed run's cumulative diff against the pinned SHA, staged untracked files
    included, is everything the agent left behind — MEMORY.md among it — so a clone at
    the same base plus this patch is the tree the next session must open on. The patch
    is written under .git/ so it can never show up in the tree or a later diff.
    """
    if not diff_text.strip():
        return
    patch = workspace.path / ".git" / "aic-extension.patch"
    patch.write_text(diff_text)
    try:
        _git("apply", str(patch), cwd=workspace.path)
    finally:
        patch.unlink(missing_ok=True)


INSTALL_TIMEOUT_S = 1800


class DependencyError(WorkspaceError):
    """The seed's dependencies could not be installed before the session."""


@dataclass
class InstallResult:
    """What the pre-install did, for `meta.request_config.workspace`.

    A failure is recorded rather than raised by default: a seed whose deps will not install
    is still a runnable condition (the agent reads and edits code either way), it just
    cannot run the test command. Quality checks need to be able to tell those runs apart from
    healthy ones, which a swallowed exception would prevent.
    """

    ran: bool
    ok: bool
    command: str
    seconds: float
    env_overrides: dict[str, str]
    detail: str = ""
    # Workspace-relative interpreter for the venv, when one was built. The agent has to be
    # told about it explicitly: a PATH override is not guaranteed to reach the agent's shell.
    python_bin: str | None = None


def _run_shell(command: str, cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    merged = {**os.environ, **(env or {})}
    return subprocess.run(
        ["bash", "-lc", command],
        cwd=str(cwd), capture_output=True, text=True,
        timeout=INSTALL_TIMEOUT_S, env=merged,
    )


def prepare_dependencies(workspace: Workspace, language: str, install_cmd: str) -> InstallResult:
    """Install the seed's dependencies while the harness still has network.

    Python seeds get a workspace-local `.venv` whose `bin` is prepended to the agent's
    `PATH`, so the seed's own `test_cmd` ("python -m pytest -q") resolves to it without the
    agent needing to know the venv exists. Node seeds install into `node_modules`, which
    `npm` resolves on its own. Both directories are in TRANSIENT_PATHS, so neither shows up
    in `workspace.diff`.
    """
    started = time.monotonic()
    lang = (language or "").lower()
    if not install_cmd.strip():
        return InstallResult(False, True, "", 0.0, {}, "seed declares no install_cmd")

    if lang.startswith("py"):
        venv = workspace.path / ".venv"
        proc = _run_shell(f"python3 -m venv {venv.name}", workspace.path)
        if proc.returncode != 0:
            return InstallResult(
                True, False, install_cmd, time.monotonic() - started, {},
                f"venv creation failed: {proc.stderr.strip()[:300]}",
            )
        env = {"PATH": f"{venv / 'bin'}:{os.environ.get('PATH', '')}", "VIRTUAL_ENV": str(venv)}
        proc = _run_shell(install_cmd, workspace.path, env=env)
        ok = proc.returncode == 0
        return InstallResult(
            True, ok, install_cmd, time.monotonic() - started, env,
            "" if ok else f"install failed ({proc.returncode}): {proc.stderr.strip()[:400]}",
            python_bin="./.venv/bin/python",
        )

    if lang.startswith(("js", "javascript", "ts", "typescript", "node")):
        proc = _run_shell(install_cmd, workspace.path)
        ok = proc.returncode == 0
        return InstallResult(
            True, ok, install_cmd, time.monotonic() - started, {},
            "" if ok else f"install failed ({proc.returncode}): {proc.stderr.strip()[:400]}",
        )

    return InstallResult(False, True, install_cmd, 0.0, {}, f"no install recipe for language {language!r}")


def effective_test_cmd(test_cmd: str, python_bin: str | None) -> str:
    """Point the seed's own test command at the pre-built venv.

    Only a leading `python`/`python3` token is rewritten, so `python -m pytest -q --no-cov`
    keeps every flag the seed verification ran it with. Without this the agent invokes
    whatever `python3` the login shell resolves — a system interpreter with none of the
    seed's dependencies — and concludes the project is broken.
    """
    if not python_bin or not test_cmd:
        return test_cmd
    head, _, tail = test_cmd.partition(" ")
    if head in ("python", "python3"):
        return f"{python_bin} {tail}".rstrip()
    return test_cmd


def init_workspace_from_directory(seed_id: str, template: Path, dest: Path) -> Workspace:
    """Make a throwaway git repo out of a plain directory, then treat it as a workspace.

    The integration fixture (tests/fixtures/toy_repo) is committed inside this repo rather
    than mirrored as a bare clone, so it needs an initial commit before there is a SHA to
    diff against.
    """
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(template, dest, ignore=COPY_IGNORE)

    _git("init", "--quiet", "-b", "main", cwd=dest)
    _exclude_transient(dest)
    _git(*GIT_IDENTITY, "add", "-A", cwd=dest)
    _git(*GIT_IDENTITY, "commit", "--quiet", "-m", f"{seed_id}: fixture baseline", cwd=dest)
    base_sha = _git("rev-parse", "HEAD", cwd=dest).stdout.strip()
    _git("checkout", "--quiet", "-b", AGENT_BRANCH, cwd=dest)

    return Workspace(path=dest, seed_id=seed_id, base_sha=base_sha, source=Path(template))
