"""Where the toolkit reads its packaged data and keeps its per-user state.

Three places, each with one job:

* **Package data** (`data/`, read-only): the model and provider registry, the fixed
  prompts, the seeds and the paper's design. Included in the package.
* **State** (`state_dir()`): things that must survive across collections and runs-roots:
  the cumulative spend ledger and the sandbox attestation. Never inside a runs-root,
  because a spend cap bounds a *key*, not one collection.
* **Cache** (`cache_dir()`): regenerable downloads: the pinned agent (Pi) and the code
  seeds' git mirrors.

`AIC_HOME` moves state and cache under one folder (tests and CI use it; so can anyone
who wants everything in one place).
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
PROMPTS_DIR = DATA_DIR / "prompts"
REGISTRY_DIR = DATA_DIR / "registry"
SEEDS_DIR = DATA_DIR / "seeds"

APP_NAME = "ai-intelligibility-collect"
HOME_ENV = "AIC_HOME"


def _platform_dir(kind: str) -> Path:
    from platformdirs import user_cache_dir, user_state_dir

    fn = user_cache_dir if kind == "cache" else user_state_dir
    return Path(fn(APP_NAME, appauthor=False))


def state_dir() -> Path:
    """Spend ledger and sandbox attestation."""
    home = os.environ.get(HOME_ENV)
    return Path(home) / "state" if home else _platform_dir("state")


def cache_dir() -> Path:
    """The pinned Pi install and the seed repositories' mirrors."""
    home = os.environ.get(HOME_ENV)
    return Path(home) / "cache" if home else _platform_dir("cache")


def spend_ledger_path() -> Path:
    return state_dir() / "spend.csv"


def attestation_path() -> Path:
    return state_dir() / "sandbox_attestation.json"


def mirrors_dir() -> Path:
    return cache_dir() / "mirrors"
