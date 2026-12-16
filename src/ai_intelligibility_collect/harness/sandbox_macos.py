"""The macOS sandbox for the code setting: one Seatbelt profile around the agent.

Pi has no sandbox by design: its built-in tools (`read`, `write`, `edit`, `bash`, `grep`,
`find`, `ls`) and every shell command they spawn run with the pi process's permissions.
The boundary is therefore drawn here, as one `sandbox-exec` profile wrapped around the
whole `pi` process tree. Pi's in-process tools sit inside the same OS boundary as its
shell, so there is exactly one enforcement layer and one thing to prove (the canary
test, `aic canary`).

Shape of the profile:

* `(allow default)` and then subtract. A deny-by-default profile is the stronger form,
  but node needs a long tail of system services and paths to start at all, and a profile
  that has to be tuned until node boots is a profile nobody can read. The three things
  the sandbox owes the user (no writes outside the run, no egress except the key proxy, no
  reading credentials) are written as explicit subtractions.
* **Writes**: denied everywhere except the workspace, the three run-directory subfolders
  Pi itself writes (its generated config, its session store, the simulator's working
  folder), the process temp dir and the few `/dev` nodes any program needs. The run
  directory *itself*, where this profile is written, is not writable: every turn is a
  fresh `pi` process that re-reads the profile, so an agent that could rewrite it would
  be confined only until it chose not to be.
* **Network**: everything denied except loopback. The key proxy is the run's only way
  out and it holds the vendor keys, while the pi process holds none
  (backends/keyproxy.py). Binding on loopback stays allowed so a seed's test suite can
  start a local server; nothing outside the machine can reach one.
* **Reads**: allowed except the credential folders (`SECRET_READ_PATHS`) and `~/.pi`. The
  latter is not about secrets: your own Pi config (extensions, a custom models.json, a
  global AGENTS.md) entering the condition would be an uncontrolled variable.

**Paths are canonicalized.** Seatbelt matches resolved paths, so `/tmp/...` written into
a profile silently matches nothing (`/tmp` is a symlink to `/private/tmp`). Every path
here goes through `os.path.realpath`, including the deny list, which also emits the
resolved target when a credential folder turns out to be a symlink.

**A documented gap.** The generated `models.json` in the run directory carries the
proxy's per-run token, and the agent can read the run directory. An agent that went
looking could therefore talk to the proxy, but the proxy forwards only to the configured
vendor routes. That gives it API calls on the run's own key, not egress to an arbitrary
host. The canary test records this as an informational check. For the same reason the
proxy's log (`api_traffic.jsonl`) sits in the run directory, which the agent cannot
write.

A code run may call itself sandboxed only when a canary attestation matches the installed
Pi, this policy and the proxy policy. Change any of the three and code runs are refused
until the canary test is re-run.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from ..paths import attestation_path
from .sandbox import SECRET_READ_PATHS, SandboxUnavailable

SANDBOX_EXEC = "/usr/bin/sandbox-exec"

# The credential folders plus your own Pi config (see the module docstring).
PI_DENY_READ_PATHS = SECRET_READ_PATHS + ("~/.pi",)


# Placeholders the rendered profile substitutes. They are part of the hashed policy, so
# the structure below is what an attestation is a statement about.
WORKSPACE_MARK = "@WORKSPACE@"
RUN_DIR_MARK = "@RUN_DIR@"

# The run-directory subpaths the sandboxed process writes: Pi's generated config
# (PI_CODING_AGENT_DIR), its session store, and the simulator's working directory. The
# run directory itself stays read-only to the agent — see the module docstring.
RUN_DIR_WRITABLE = ("pi_agent", "pi_sessions", "_sim_cwd")
TMP_MARK = "@TMP@"
DENY_READ_MARK = "@DENY_READ@"

RUN_DIR_WRITE_RULES = "\n".join(
    f'  (subpath "{RUN_DIR_MARK}/{name}")' for name in RUN_DIR_WRITABLE
)

PROFILE_TEMPLATE = f"""(version 1)
;; ai-intelligibility-collect code-setting fence (docs/sandbox.md). Generated; do not hand-edit.
;; Allow-default, then subtract writes, non-loopback network, and credential reads.
(allow default)

;; ---------------------------------------------------------------- writes
;; The workspace, the three run-directory subpaths Pi writes, and the process temp dir.
;; Everything the agent does that outlives the run has to land in one of these, which is
;; what makes `workspace.diff` the complete record of the episode. The run directory
;; itself is not among them: this profile lives there, and every turn re-reads it.
(deny file-write*)
(allow file-write*
  (subpath "{WORKSPACE_MARK}")
{RUN_DIR_WRITE_RULES}
  (subpath "{TMP_MARK}")
  (literal "/dev/null")
  (literal "/dev/zero")
  (literal "/dev/random")
  (literal "/dev/urandom")
  (literal "/dev/stdout")
  (literal "/dev/stderr")
  (literal "/dev/dtracehelper")
  (regex #"^/dev/tty")
  (regex #"^/dev/fd/"))

;; ---------------------------------------------------------------- reads
;; Allow-default minus credentials and your own agent config.
(deny file-read*
{DENY_READ_MARK})

;; ---------------------------------------------------------------- network
;; Loopback only: the key proxy is the run's single egress and it holds the keys.
;; The three operations are allowed separately and deliberately. `(allow network*
;; (local ip "localhost:*"))` reads like "loopback only" and is not: the *local* end of
;; an outbound connection is always on this host, so that one filter re-opens the whole
;; internet. Measured — under the first draft of this profile the agent's shell fetched
;; 1.1.1.1 and a Google address while DNS stayed blocked, which is precisely the kind of
;; rule that looks like protection and provides none.
(deny network*)
(allow network-bind (local ip "localhost:*"))
(allow network-inbound (local ip "localhost:*"))
(allow network-outbound (remote ip "localhost:*"))
"""


def _sha256_json(payload: object) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def policy_document() -> dict:
    """The path-independent statement of what the sandbox enforces.

    Hashed rather than the rendered profile: the rendered text differs per run (workspace,
    run dir, temp dir), while the policy an attestation vouches for does not.
    """
    return {
        "template": PROFILE_TEMPLATE,
        "deny_read": list(PI_DENY_READ_PATHS),
        "network": "loopback-only",
        "sandbox_exec": SANDBOX_EXEC,
    }


def profile_sha256() -> str:
    return _sha256_json(policy_document())


def proxy_policy_sha256(providers=None) -> str:
    """Hash of what the key proxy enforces and where it can forward.

    Stored in the attestation alongside the profile hash, because Seatbelt controls only
    half of the sandbox's network access: loopback is open, and what loopback *reaches*
    is this policy. Add a provider, change an upstream, or drop the run-token check, and
    the canary test's evidence no longer describes the machine.
    """
    from ..backends.keyproxy import AUTH_HEADERS
    from ..config import load_provider_registry

    providers = providers or load_provider_registry()
    return _sha256_json({
        "run_token_required": True,
        "auth_headers_stripped": sorted(AUTH_HEADERS),
        "routes": {k: p.upstream for k, p in providers.providers.items()},
    })


def _real(path) -> str:
    return os.path.realpath(str(path))


def _deny_read_targets(home: Path | None = None) -> list[str]:
    """Absolute deny-read paths, plus the resolved target of any that is a symlink.

    Seatbelt matches canonical paths, so denying only `~/.claude` when it is a symlink
    elsewhere would deny nothing at all.
    """
    h = Path(home) if home is not None else Path(os.path.expanduser("~"))
    targets: list[str] = []
    for entry in PI_DENY_READ_PATHS:
        literal = str(h / entry.removeprefix("~/")) if entry.startswith("~/") else entry
        for candidate in (literal, _real(literal)):
            if candidate not in targets:
                targets.append(candidate)
    return targets


def render_profile(
    workspace: Path,
    run_dir: Path,
    home: Path | None = None,
    tmp_dir: Path | None = None,
) -> str:
    """The profile text for one run, with every path canonicalized."""
    deny_block = "\n".join(f'  (subpath "{p}")' for p in _deny_read_targets(home))
    tmp = _real(tmp_dir if tmp_dir is not None else tempfile.gettempdir())
    return (
        PROFILE_TEMPLATE
        .replace(WORKSPACE_MARK, _real(workspace))
        .replace(RUN_DIR_MARK, _real(run_dir))
        .replace(TMP_MARK, tmp)
        .replace(DENY_READ_MARK, deny_block)
    )


def check_toolchain_readable(home: Path | None = None) -> None:
    """Refuse a profile that would deny reading the `pi` or `node` it is about to run.

    The failure mode this prevents is a confusing one: the profile applies, node cannot
    load, and every turn fails with an exec error that says nothing about the sandbox.
    """
    denied = tuple(_deny_read_targets(home))
    from ..backends.agent import pi_executable
    for tool in ("pi", "node"):
        found = pi_executable() if tool == "pi" else shutil.which(tool)
        if not found:
            continue
        resolved = _real(found)
        for path in denied:
            if resolved == path or resolved.startswith(path.rstrip("/") + "/"):
                raise SandboxUnavailable(
                    f"the sandbox denies reads of {path}, but `{tool}` resolves to "
                    f"{resolved} underneath it: the sandboxed pi process could not "
                    "start. Install the pinned Pi version outside the denied paths."
                )


def write_profile(
    dest: Path,
    workspace: Path,
    run_dir: Path,
    home: Path | None = None,
    tmp_dir: Path | None = None,
) -> tuple[Path, str]:
    """Write the run's profile and return its path plus the policy hash."""
    check_toolchain_readable(home)
    # The temp dir is writable inside the sandbox, so a run directory under it would let
    # the agent rewrite the profile that confines it (the canary test catches exactly
    # this).
    tmp = _real(tmp_dir if tmp_dir is not None else tempfile.gettempdir())
    rd = _real(run_dir)
    if rd == tmp or rd.startswith(tmp.rstrip("/") + "/"):
        raise SandboxUnavailable(
            f"the run folder {rd} is inside the temp folder {tmp}, which the sandbox lets "
            "the agent write to: the agent could rewrite its own sandbox profile. Use a "
            "runs-root outside the temp folder."
        )
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_profile(workspace, run_dir, home=home, tmp_dir=tmp_dir))
    return dest, profile_sha256()


def sandbox_command_prefix(profile_path: Path) -> tuple[str, ...]:
    """What every `pi` invocation is prefixed with. macOS does not allow nested profiles,
    so this wraps the tree exactly once, at the top."""
    return (SANDBOX_EXEC, "-f", str(profile_path))


def sandbox_exec_available() -> bool:
    return platform.system() == "Darwin" and Path(SANDBOX_EXEC).exists()


sandbox_available = sandbox_exec_available


@dataclass(frozen=True)
class Attestation:
    """The canary test's verdict for one (Pi version, sandbox policy, proxy policy) triple."""

    pi_version: str
    profile_sha256: str
    proxy_policy_sha256: str
    platform: str
    model: str
    passed: bool
    checked_at: str
    checks: list[dict]
    # Records of the proxy-policy hash being moved forward to a new route list without
    # re-running the canary (kept for compatibility with older attestations; `aic canary`
    # is free, so re-running it is the better habit).
    carried_forward: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path | None = None) -> Attestation | None:
        path = Path(path) if path is not None else attestation_path()
        if not path.exists():
            return None
        raw = json.loads(path.read_text())
        return cls(
            pi_version=raw["pi_version"],
            profile_sha256=raw["profile_sha256"],
            proxy_policy_sha256=raw["proxy_policy_sha256"],
            platform=raw.get("platform", ""),
            model=raw.get("model", ""),
            passed=bool(raw["passed"]),
            checked_at=raw.get("checked_at", ""),
            checks=raw.get("checks", []),
            carried_forward=raw.get("carried_forward", []),
        )

    def save(self, path: Path | None = None) -> Path:
        path = Path(path) if path is not None else attestation_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=2) + "\n")
        return path


def require_sandbox(
    pi_version: str,
    profile_sha: str,
    proxy_sha: str,
    attestation_path: Path | None = None,
) -> Attestation:
    """Check before sandboxed code collection under Pi: refuse unless the sandbox was
    proven *here*, on this Pi, against this policy.

    Each refusal names its own cause: "no Seatbelt", "never proven", "proven on a
    different Pi" and "the policy changed" call for different fixes, and one generic
    error would hide which applies.
    """
    if not sandbox_exec_available():
        raise SandboxUnavailable(
            f"{SANDBOX_EXEC} is unavailable on this platform ({platform.system()}): this "
            "sandbox is macOS Seatbelt only. See docs/sandbox.md."
        )
    att = Attestation.load(attestation_path)
    if att is None:
        raise SandboxUnavailable(
            "no record of a passed sandbox test: run `aic canary` to test the sandbox on "
            "this machine before collecting code runs."
        )
    if not att.passed:
        failed = [c["name"] for c in att.checks if not c.get("passed")]
        raise SandboxUnavailable(f"the last `aic canary` run FAILED these checks: {failed}")
    if att.pi_version != pi_version:
        raise SandboxUnavailable(
            f"attestation was made on pi {att.pi_version} but {pi_version} is installed; "
            "re-run `aic canary`."
        )
    if att.profile_sha256 != profile_sha:
        raise SandboxUnavailable(
            "the Seatbelt policy changed since the attestation was made "
            f"({att.profile_sha256[:12]} != {profile_sha[:12]}); re-run "
            "`aic canary`."
        )
    if att.proxy_policy_sha256 != proxy_sha:
        raise SandboxUnavailable(
            "the key-proxy policy changed since the attestation was made "
            f"({att.proxy_policy_sha256[:12]} != {proxy_sha[:12]}): loopback is the one "
            "thing the sandbox lets through, so what the proxy forwards is part of the "
            "boundary. Re-run `aic canary`."
        )
    return att
