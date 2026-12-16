"""Linux sandbox for the code setting: an UNSUPPORTED STUB.

The authors collected the code setting on macOS only, and this toolkit supports it only
there (sandbox_macos.py). This file states the interface a Linux sandbox must implement so
that someone can write one; nothing here is written, run or tested by the authors.

If you (or your coding agent) implement it:

1. Read docs/sandbox.md: what the macOS sandbox allows and denies, and every check
   the canary test (`aic canary`) makes. A Linux sandbox must pass the same checks.
2. Implement the five functions below with the same signatures and meanings as in
   sandbox_macos.py. bubblewrap (`bwrap`) can express all three rules (read-only binds
   plus writable binds for the allowed paths, `--unshare-net` plus a loopback-only
   network namespace, and masking the credential folders with empty tmpfs mounts); a
   rootless container is another option.
3. Remove the `NotImplementedError`s, run `aic canary`, and read every check's result.
   A run is sandboxed only when the attestation says every required check passed.

Until then, `aic run` refuses code cells on Linux. Chat and essay runs need no sandbox
and work on Linux as they are.
"""
from __future__ import annotations

from pathlib import Path

from .sandbox import SandboxUnavailable

UNSUPPORTED = (
    "the code setting's sandbox is implemented for macOS only. On Linux, "
    "harness/sandbox_linux.py is an unsupported stub: see docs/sandbox.md to write and "
    "test your own sandbox. Chat and essay runs do not need it."
)


def sandbox_available() -> bool:
    """True when this machine can run the sandbox at all."""
    return False


def profile_sha256() -> str:
    """Hash of the path-independent policy the sandbox enforces (what an attestation vouches
    for). Must change whenever the rules change."""
    raise NotImplementedError(UNSUPPORTED)


def proxy_policy_sha256(providers=None) -> str:
    """Hash of what the key proxy forwards to; reuse sandbox_macos.proxy_policy_sha256."""
    raise NotImplementedError(UNSUPPORTED)


def write_profile(dest: Path, workspace: Path, run_dir: Path, **kwargs) -> tuple[Path, str]:
    """Write this run's sandbox policy into the run directory; return (path, policy hash)."""
    raise NotImplementedError(UNSUPPORTED)


def sandbox_command_prefix(profile_path: Path) -> tuple[str, ...]:
    """The argv prefix that runs the agent inside the sandbox (e.g. ("bwrap", ...))."""
    raise NotImplementedError(UNSUPPORTED)


def require_sandbox(agent_version: str, profile_sha: str, proxy_sha: str,
                    attestation_path: Path | None = None):
    """Refuse unless a passing attestation matches this agent and these policies."""
    raise SandboxUnavailable(UNSUPPORTED)
