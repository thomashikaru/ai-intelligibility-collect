"""The pinned agent: find it, install it, report its version.

Every model in the study is driven by Pi (`@earendil-works/pi-coding-agent`), a small
open-source coding agent that speaks every vendor's API dialect. Its version is part of
the condition (its default prompt and tools are what the code setting studies), so the
toolkit runs one pinned version, installed into its own cache folder by `aic install-agent`
rather than whatever `pi` happens to be on PATH.

Lookup order for the executable:

1. `AIC_PI_BIN`, if set (an explicit path; used by tests and by unusual setups);
2. the pinned install in the cache folder (`aic install-agent`);
3. `pi` on PATH (its version must still equal the pin, or runs refuse to start).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from ..paths import cache_dir

PI_BIN_ENV = "AIC_PI_BIN"
DEFAULT_PACKAGE = "@earendil-works/pi-coding-agent"
DEFAULT_VERSION = "0.84.4"
# Pi 0.84.4 declares node >= 22.19.
MIN_NODE = (22, 19)


def pinned_install_dir(version: str = DEFAULT_VERSION) -> Path:
    return cache_dir() / "pi" / version


def pinned_executable(version: str = DEFAULT_VERSION) -> Path:
    return pinned_install_dir(version) / "node_modules" / ".bin" / "pi"


def pi_executable(version: str | None = None) -> str:
    """The `pi` to run (see the module docstring for the order)."""
    explicit = os.environ.get(PI_BIN_ENV)
    if explicit:
        return explicit
    if version is None:
        from ..config import load_provider_registry
        version = load_provider_registry().pi_version_pin
    pinned = pinned_executable(version)
    if pinned.exists():
        return str(pinned)
    return shutil.which("pi") or "pi"


def node_version() -> tuple[int, ...] | None:
    try:
        out = subprocess.run(["node", "--version"], capture_output=True, text=True,
                             check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None
    try:
        return tuple(int(x) for x in out.lstrip("v").split("."))
    except ValueError:
        return None


def install_pi(package: str = DEFAULT_PACKAGE, version: str = DEFAULT_VERSION,
               quiet: bool = False) -> Path:
    """`npm install` the pinned Pi into the cache folder; return the executable's path.

    Install scripts are skipped (`--ignore-scripts`): Pi needs none to run, and the
    toolkit should not execute a dependency's install hooks on the user's machine.
    """
    node = node_version()
    if node is None:
        raise RuntimeError("Node.js is not installed. Pi needs Node >= "
                           f"{'.'.join(map(str, MIN_NODE))} (https://nodejs.org).")
    if node[:2] < MIN_NODE:
        raise RuntimeError(f"Node {'.'.join(map(str, node))} is too old; Pi {version} "
                           f"needs >= {'.'.join(map(str, MIN_NODE))}.")
    if shutil.which("npm") is None:
        raise RuntimeError("npm is not installed (it comes with Node.js).")
    dest = pinned_install_dir(version)
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["npm", "install", "--prefix", str(dest), "--no-audit", "--no-fund",
           "--ignore-scripts", f"{package}@{version}"]
    subprocess.run(cmd, check=True, capture_output=quiet)
    exe = pinned_executable(version)
    if not exe.exists():
        raise RuntimeError(f"npm finished but {exe} does not exist")
    return exe
