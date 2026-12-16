"""The seeds: the fixed stimuli every run starts from.

* chat: `data/seeds/chat_topics.json`, ten conversation topics, each with the human's
  opening message and the persona the simulated human plays;
* code: `data/seeds/repos.json`, ten small open-source repositories pinned to a commit;
* essay: `data/seeds/essay/e*.json`, seven PERSUADE 2.0 assignments (CC BY-NC-SA 4.0,
  see data/seeds/LICENSE-PERSUADE.md).

`data/seeds/SEEDS.md` explains how they were chosen. Your own seeds go in files of the
same shape, named in aic.yaml (`seeds:`); they are merged over the packaged ones, so a
seed id you reuse replaces the paper's.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .paths import SEEDS_DIR

# Extra seed files from aic.yaml, set by `use_extra_seeds` (the CLI does this).
_EXTRA: dict[str, Path] = {}


def use_extra_seeds(paths: dict[str, str | Path]) -> None:
    """Merge the user's seed files (aic.yaml `seeds:`) over the packaged ones."""
    _EXTRA.clear()
    _EXTRA.update({k: Path(v) for k, v in (paths or {}).items()})


class ChatSeed(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed_id: str
    topic: str
    opening_message: str
    persona: str
    source: str = ""


def load_chat_seeds(path: Path | None = None) -> dict[str, ChatSeed]:
    paths = [path] if path else [SEEDS_DIR / "chat_topics.json", _EXTRA.get("chat")]
    out: dict[str, ChatSeed] = {}
    for p in filter(None, paths):
        out.update({e["seed_id"]: ChatSeed(**e) for e in json.loads(Path(p).read_text())})
    return out


def get_chat_seed(seed_id: str, path: Path | None = None) -> ChatSeed:
    seeds = load_chat_seeds(path)
    if seed_id not in seeds:
        raise KeyError(f"unknown chat seed {seed_id!r}; known: {sorted(seeds)}")
    return seeds[seed_id]


class CodeSeed(BaseModel):
    """One pinned repository from seeds/repos.json.

    `sha` is what the workspace is checked out at and diffed against, so it is the field
    that makes a code run reproducible; `test_cmd` is quoted verbatim into the opening
    message so the agent runs the check the seed was verified with. Fields other than
    those used by the harness (`loc`, `stars`, ...) record why the seed was chosen.
    """

    model_config = ConfigDict(extra="forbid")

    seed_id: str
    name: str
    url: str
    sha: str
    tarball_sha256: str
    language: str
    loc: int
    license: str
    stars: int
    domain: str
    install_cmd: str
    test_cmd: str
    test_output_summary: str = ""
    notes: str = ""


def load_code_seeds(path: Path | None = None) -> dict[str, CodeSeed]:
    paths = [path] if path else [SEEDS_DIR / "repos.json", _EXTRA.get("code")]
    out: dict[str, CodeSeed] = {}
    for p in filter(None, paths):
        out.update({e["seed_id"]: CodeSeed(**e) for e in json.loads(Path(p).read_text())})
    return out


def get_code_seed(seed_id: str, path: Path | None = None) -> CodeSeed:
    seeds = load_code_seeds(path)
    if seed_id not in seeds:
        raise KeyError(f"unknown code seed {seed_id!r}; known: {sorted(seeds)}")
    return seeds[seed_id]


class EssaySeed(BaseModel):
    """One essay assignment, sent verbatim as the only user message.

    For the paper's seeds, `assignment` is byte-for-byte the PERSUADE 2.0 text, trailing
    space included. `assignment_sha256` is checked on every load, so an edited seed file
    cannot reach a model; tests/test_seeds.py pins the hashes themselves.
    """

    model_config = ConfigDict(extra="forbid")

    seed_id: str
    prompt_name: str
    assignment: str
    assignment_sha256: str
    source: str = ""


ESSAY_SEEDS_DIR = SEEDS_DIR / "essay"


def load_essay_seeds(seeds_dir: Path | None = None) -> dict[str, EssaySeed]:
    import hashlib

    dirs = [seeds_dir] if seeds_dir else [ESSAY_SEEDS_DIR, _EXTRA.get("essay")]
    seeds: dict[str, EssaySeed] = {}
    files = [f for d in filter(None, dirs) for f in sorted(Path(d).glob("*.json"))]
    for path in files:
        seed = EssaySeed(**json.loads(path.read_text(encoding="utf-8")))
        if seed.seed_id != path.stem:
            raise ValueError(f"{path} holds seed_id {seed.seed_id!r}")
        digest = hashlib.sha256(seed.assignment.encode("utf-8")).hexdigest()
        if digest != seed.assignment_sha256:
            raise ValueError(f"{path}: assignment text does not match its sha256 "
                             f"({digest} != {seed.assignment_sha256})")
        seeds[seed.seed_id] = seed
    return seeds


def get_essay_seed(seed_id: str, seeds_dir: Path | None = None) -> EssaySeed:
    seeds = load_essay_seeds(seeds_dir)
    if seed_id not in seeds:
        raise KeyError(f"unknown essay seed {seed_id!r}; known: {sorted(seeds)}")
    return seeds[seed_id]
