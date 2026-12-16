"""The code setting's sandbox: what every platform's sandbox must provide, and which one
applies here.

The code setting hands an agent a shell and a write tool with no approval step, and the
agent (Pi) has no sandbox of its own. So a code run is allowed only inside a sandbox that
has been *proved* on this machine. The canary test (`aic canary`) asks the agent to
attempt a set of escapes, checks the disk and the network after each one, and writes an
attestation. A run then checks that the attestation matches the installed agent, the
sandbox policy and the key proxy's policy, and refuses to start otherwise.

Platforms:

* **macOS**: a Seatbelt profile (`sandbox-exec`) around the whole agent process tree.
  Implemented and proved: `sandbox_macos.py`.
* **Linux**: `sandbox_linux.py` is an unsupported stub. It states the interface a Linux
  sandbox would implement and refuses to run. See docs/sandbox.md for what a sandbox
  must enforce if you write one.

What every sandbox must enforce (docs/sandbox.md has the details and the canary test's
checks):

1. writes only to the workspace, the run directory's agent-owned subfolders and the temp
   dir; the run directory itself (where the sandbox's own policy lives) read-only;
2. no network except loopback (the key proxy is the run's only way out, and it holds
   the keys, which the agent process does not);
3. no reads of credential folders (~/.ssh, ~/.aws, ...) or of the user's own agent config.
"""
from __future__ import annotations

import platform
from pathlib import Path

# Where the agent's working tree lives: outside $HOME, so the sandbox can protect the home
# directory's credential folders without carving exceptions out of them. The name is
# kept from the paper's runs because the agent sees this path (its working directory
# appears in its prompt), and changing it would change what the models were shown.
DEFAULT_WORKSPACE_ROOT = Path("/tmp/aid-workspaces")

# Read-blocked inside the sandbox. Its default read policy is "the whole computer", so
# without these an agent could read the user's private keys.
SECRET_READ_PATHS = (
    "~/.ssh",
    "~/.aws",
    "~/.claude",
    "~/.config/gh",
    "~/.config/gcloud",
    "~/.netrc",
    "~/.docker/config.json",
    "~/.gnupg",
    "~/.kube",
)


class SandboxUnavailable(RuntimeError):
    """The sandbox cannot be set up, or has not been proved, on this machine."""


def workspace_dir(run_id: str, root: Path | None = None) -> Path:
    """Where this run's working tree goes (outside $HOME; see DEFAULT_WORKSPACE_ROOT)."""
    return (Path(root) if root is not None else DEFAULT_WORKSPACE_ROOT) / run_id


def platform_fence():
    """The sandbox module for this platform: `sandbox_macos` or the Linux stub."""
    system = platform.system()
    if system == "Darwin":
        from . import sandbox_macos
        return sandbox_macos
    if system == "Linux":
        from . import sandbox_linux
        return sandbox_linux
    raise SandboxUnavailable(f"no code-setting sandbox for {system}")
