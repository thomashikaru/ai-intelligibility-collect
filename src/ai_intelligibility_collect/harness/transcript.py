"""Crash-safe transcript writer and run-directory bookkeeping.

Events are validated against `ai_intelligibility_collect.schema.TranscriptEvent` and flushed line by line as
they happen, so a run killed mid-flight (usage limit, Ctrl-C, machine sleep) still leaves
every completed turn on disk. `meta.json` is written with `status="running"` before the
first call and atomically replaced at the end, which is what makes an interrupted run
detectable rather than silently truncated.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from ..schema import RunMeta, TranscriptEvent

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def harness_version(repo_root: Path | None = None) -> str:
    """The toolkit's version, plus the git commit when it runs from a git checkout,
    suffixed `-dirty` when that tree has uncommitted changes: a run collected from an
    edited harness must be identifiable as such."""
    from .. import __version__

    root = repo_root or PACKAGE_ROOT
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return __version__
    return f"{__version__}+g{sha}-dirty" if dirty else f"{__version__}+g{sha}"


def retire_existing_run_dir(run_dir: Path) -> Path | None:
    """Move a non-empty previous attempt aside so a rerun starts clean.

    Rerunning is the resume story for this harness: the old directory is preserved as
    `<name>.failed-<timestamp>` rather
    than deleted, because a partial transcript is still evidence about what went wrong.
    """
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    retired = run_dir.with_name(f"{run_dir.name}.failed-{stamp}")
    run_dir.rename(retired)
    return retired


def _home_as_tilde(obj):
    """Paths under your home folder written as `~/...`, so a meta.json you share does
    not carry your user name. Nothing reads these paths back."""
    home = str(Path.home())
    if isinstance(obj, str):
        return "~" + obj[len(home):] if obj == home or obj.startswith(home + "/") else obj
    if isinstance(obj, dict):
        return {k: _home_as_tilde(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_home_as_tilde(v) for v in obj]
    return obj


def write_meta(meta: RunMeta, path: Path) -> None:
    """Atomic replace, so meta.json is never observed half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_home_as_tilde(meta.model_dump()), indent=2) + "\n")
    os.replace(tmp, path)


class TranscriptWriter:
    """Append-only, flushed-per-event writer over `transcript.jsonl`."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Appending to an existing transcript continues its event index — the extension
        # path for multi-session code runs. Fresh runs never see this:
        # retirement guarantees the file does not pre-exist.
        self._idx = 0
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                self._idx = sum(1 for _ in fh)
        self._fh = self.path.open("a", encoding="utf-8")
        self.events: list[TranscriptEvent] = []
        # Merged into every event unless the caller sets the field explicitly. The code
        # harness keeps the current turn's session_idx/turn_in_session/turn_role here so
        # every row of a turn — capture rows, system events, refusals — carries them
        # without threading the values through each call site.
        self.defaults: dict = {}

    def append(self, **fields) -> TranscriptEvent:
        for key, value in self.defaults.items():
            fields.setdefault(key, value)
        fields.setdefault("timestamp", utcnow())
        event = TranscriptEvent(idx=self._idx, **fields)
        self._idx += 1
        self._fh.write(json.dumps(event.model_dump()) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.events.append(event)
        return event

    def system_event(self, turn_idx: int, text: str, event_type: str = "note") -> TranscriptEvent:
        return self.append(
            turn_idx=turn_idx, role="system_event", event_type=event_type, text=text
        )

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> TranscriptWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
