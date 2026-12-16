"""Backend resolution: the registry -> one run's agent context.

The harness never builds sessions itself: it asks the spec returned by
`resolve_backend` for a session factory and for the meta fields the backend is
responsible for. For a run, `resolve_backend` builds:

1. a fresh Pi config folder (`PI_CODING_AGENT_DIR`) inside the run directory, with a
   generated `settings.json` (compaction and Pi's own retries off: the harness handles
   retries, and the context window is part of the condition) and a generated
   `models.json` (every registry model, explicit: max output tokens, thinking level map,
   costs zeroed, because `pricing` is the one cost authority);
2. the key proxy on 127.0.0.1, whose port the generated base URLs point at, so the Pi
   process holds no secrets (backends/keyproxy.py);
3. a version check: the installed Pi must equal the pinned version (providers.yaml);
   `AIC_PI_VERSION_PIN` overrides the pin for local experiments, and meta.json records
   that it did.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import uuid
from functools import lru_cache
from pathlib import Path

from ..config import (
    ModelEntry,
    ModelRegistry,
    ProviderRegistry,
    load_provider_registry,
)
from .agent import pi_executable
from .base import BackendError
from .keyproxy import GcpAdcToken, KeyProxy, Route
from .pi import PiRuntime, PiSession
from .text_completion import DEFAULT_MAX_TOKENS as TEXT_MAX_TOKENS_DEFAULT
from .text_completion import (
    DOCUMENT_FRAME_DESCRIPTION,
    DOCUMENT_FRAME_SHA256,
    FRAME_DESCRIPTION,
    FRAME_SHA256,
    TextCompletionSession,
)

PIN_OVERRIDE_ENV = "AIC_PI_VERSION_PIN"

# Not a Pi dialect: a provider row with this `api` is a base model driven by
# ai_intelligibility_collect.backends.text_completion. Such rows are left out of the
# generated Pi models.json and keep their route on the key proxy.
TEXT_COMPLETIONS_API = "text-completions"

# Fixed max output for every model in both settings.
MAX_TOKENS_DEFAULT = 32000

# Environment the pi subprocess runs with.
PI_ENV = {
    "PI_OFFLINE": "1",
    "PI_SKIP_VERSION_CHECK": "1",
    "PI_TELEMETRY": "0",
    # The AWS SDK talks HTTP/2 to Bedrock by default (NodeHttp2Handler); the key proxy
    # answers HTTP/1.x, so without this every Bedrock call fails at the transport —
    # measured 2026-09-02 by removing it and re-running a Bedrock call through the
    # proxy, which then died with "pi returned an error: Protocol error". Set
    # unconditionally: it is inert for the providers that are not Bedrock, and a flag
    # that only appears on some runs is a flag that is wrong on the others.
    "AWS_BEDROCK_FORCE_HTTP1": "1",
}

# Stripped from the pi subprocess environment: nested-Claude markers (hygiene) and
# PI_* vars that would override the generated per-run config. Provider key vars are
# stripped too, computed from the provider registry at resolve time — the Pi process
# must hold no secrets.
PI_STRIP_ENV = (
    "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION",
    "PI_CODING_AGENT_SESSION_DIR", "PI_CACHE_RETENTION", "PI_PACKAGE_DIR",
)

# Stripped by prefix, then re-seeded from PI_ENV. Every ambient AWS_* variable is a
# potential answer to "who pays for this call and where does it go": AWS_PROFILE and
# AWS_ACCESS_KEY_ID/SECRET/SESSION_TOKEN would substitute your own credentials
# for the run token, AWS_REGION would move the region out from under the `us.` profiles,
# and AWS_BEDROCK_SKIP_AUTH would stop Pi presenting the run token at all — which the
# proxy would answer with a 403. None of them belong in the condition.
#
# The same reasoning for Google. Pi's Vertex route
# reads GOOGLE_CLOUD_API_KEY, GOOGLE_APPLICATION_CREDENTIALS and GOOGLE_CLOUD_PROJECT /
# LOCATION from its environment as fallbacks to models.json; the condition must come from
# models.json and the proxy only. Stripped by prefix, so a new variable cannot slip through.
PI_STRIP_ENV_PREFIXES = ("AWS_", "GOOGLE_", "GCLOUD_", "GEMINI_", "CLOUDSDK_")

GCP_ADC = "gcp-adc"


def gcp_credentials_problem() -> str | None:
    """None when Google application-default credentials can be loaded, else why not.

    Reads the credentials file only; nothing goes over the network. Run before any run
    that calls a Vertex provider, in the same place a missing key env var is caught."""
    try:
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError
    except ImportError as e:  # the dependency is declared; this is a broken environment
        return f"google-auth is not importable ({e})"
    try:
        google.auth.default()
    except DefaultCredentialsError as e:
        return (f"no Google application-default credentials ({e}); run "
                f"`gcloud auth application-default login`")
    return None


def make_gcp_token_source(project: str | None) -> GcpAdcToken:
    """The proxy's token source for a Vertex route. A function so the loopback rehearsal
    and tests can substitute a fake without touching the real credentials."""
    return GcpAdcToken(project=project)


class MissingProviderKey(BackendError):
    """A run needs a provider whose key env var is not exported (or, for Vertex, whose
    Google credentials cannot be loaded). Never retryable."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- versions --------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _pi_version_of(executable: str) -> str:
    out = subprocess.run([executable, "--version"], capture_output=True, text=True,
                         check=True)
    return out.stdout.strip()


def pi_version() -> str:
    return _pi_version_of(pi_executable())


def pi_version_line() -> str:
    """"pi <v> / pi-ai <v> / node <v>" for meta. Best-effort on the
    pi-ai component: it is read from the installed package next to the pi binary."""
    try:
        pi_v = pi_version()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"
    pi_ai_v = "unknown"
    bin_path = shutil.which(pi_executable())
    if bin_path:
        root = Path(os.path.realpath(bin_path))
        for parent in root.parents:
            candidate = parent / "node_modules" / "@earendil-works" / "pi-ai" / "package.json"
            if candidate.exists():
                try:
                    pi_ai_v = json.loads(candidate.read_text())["version"]
                except (ValueError, KeyError, OSError):
                    pass
                break
    try:
        node_v = subprocess.run(["node", "--version"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        node_v = "unknown"
    return f"pi {pi_v} / pi-ai {pi_ai_v} / node {node_v}"


def assert_pi_pin(providers: ProviderRegistry) -> str:
    """The installed pi must equal the pin; the override env var exists for the fully
    local rehearsal only and its use is recorded in meta."""
    pin = os.environ.get(PIN_OVERRIDE_ENV) or providers.pi_version_pin
    try:
        actual = pi_version()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError) as e:
        raise BackendError(
            "the agent (Pi) is not installed or not runnable; install the pinned "
            "version with `aic install-agent`"
        ) from e
    if actual != pin:
        raise BackendError(
            f"pi --version is {actual}, but the pin is {pin}. Run `aic install-agent` "
            f"to install the pinned version (it does not touch any other `pi` you have)"
        )
    return pin


# --- generated Pi config ---------------------------------------------------------------

def build_settings_json() -> dict:
    return {
        # The harness handles retries; the context window is the condition, not something
        # to summarize mid-run.
        "compaction": {"enabled": False},
        "retry": {"enabled": False},
        "enableInstallTelemetry": False,
        "defaultProjectTrust": "never",
        "quietStartup": True,
    }


def build_models_json(registry: ModelRegistry, providers: ProviderRegistry,
                      proxy_base: str, run_token: str) -> dict:
    """Every registry model, explicit, with costs zeroed and base URLs on the proxy."""
    out: dict = {"providers": {}}
    for prov_key, prov in providers.providers.items():
        rows = [m for m in registry.models.values() if m.provider == prov_key]
        if not rows or prov.api == TEXT_COMPLETIONS_API:
            continue
        models = []
        for m in rows:
            cfg = dict(m.pi_model_config)
            model_obj: dict = {
                "id": m.api_id,
                "name": m.key,
                "reasoning": bool(cfg.pop("reasoning", True)),
                "maxTokens": cfg.pop("maxTokens", MAX_TOKENS_DEFAULT),
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }
            model_obj.update(cfg)  # contextWindow, thinkingLevelMap, compat, ...
            models.append(model_obj)
        entry: dict = {
            "baseUrl": f"{proxy_base}/{prov_key}",
            "api": prov.api,
            "apiKey": run_token,
            "models": models,
        }
        if prov.compat:
            entry["compat"] = prov.compat
        out["providers"][prov_key] = entry
    return out


# --- specs -----------------------------------------------------------------------------

class PiSpec:
    """Run-scoped Pi backend: generated config, key proxy, session factories."""

    backend = "pi"
    auth_mode = "api_key"
    cache_write_ttl = "5m"  # Pi's default short retention; priced at 1.25x
    session_log_prefix = "pi_session"

    def __init__(self, run_dir: Path, subject: ModelEntry, entries: tuple[ModelEntry, ...],
                 registry: ModelRegistry, providers: ProviderRegistry,
                 command_prefix: tuple[str, ...] = ()) -> None:
        self.providers = providers
        # `sandbox-exec -f <profile>` in the sandboxed code setting, empty otherwise;
        # the caller does the sandbox check (ai_intelligibility_collect.harness.sandbox_macos),
        # and the spec just runs what it is handed. The simulator's sessions share the
        # runtime and so share the sandbox.
        self.command_prefix = tuple(command_prefix)
        self.registry = registry
        self.subject = subject
        self.provider_key = subject.provider
        prov = providers[subject.provider]
        self.assistant_name = prov.assistant_name
        self.vendor_name = prov.vendor_name

        self.pin = assert_pi_pin(providers)
        self.tool_version = pi_version_line()

        # Keys are checked only for the providers this run will actually call. Grouped
        # by env var rather than by model: four Bedrock providers share one key, so
        # naming the models per provider would report one missing export four times.
        missing: dict[str, list[str]] = {}
        gcp_problem: str | None = None
        for entry in entries:
            p = providers[entry.provider]
            if p.key_env and not os.environ.get(p.key_env):
                missing.setdefault(p.key_env, []).append(entry.key)
            elif p.auth_style == GCP_ADC:
                gcp_problem = gcp_problem or gcp_credentials_problem()
                if gcp_problem:
                    missing.setdefault(gcp_problem, []).append(entry.key)
                elif not p.gcp_project:
                    missing.setdefault(
                        f"{p.gcp_project_env} (the Google Cloud project to bill)", []
                    ).append(entry.key)
        if missing:
            detail = "; ".join(
                f"{env} (needed by {', '.join(sorted(set(keys)))})"
                for env, keys in sorted(missing.items())
            )
            raise MissingProviderKey(f"not exported: {detail}")

        # Resolved because PI_CODING_AGENT_DIR and the session dir reach the Pi
        # subprocess as strings while its own cwd is elsewhere (the run's cwd/): a
        # relative runs-root would make Pi miss this context and silently fall back
        # to defaults — no proxy baseUrl, no custom providers (observed: every cell
        # failed with "Unknown provider \"bedrock-anthropic\"").
        run_dir = Path(run_dir).resolve()
        agent_dir = run_dir / "pi_agent"
        session_dir = run_dir / "pi_sessions"
        agent_dir.mkdir(parents=True, exist_ok=True)
        session_dir.mkdir(parents=True, exist_ok=True)

        self.run_token = f"aic-{uuid.uuid4().hex}"
        routes = {}
        strip = set(PI_STRIP_ENV)
        for prov_key, p in providers.providers.items():
            key = os.environ.get(p.key_env) if p.key_env else p.placeholder_key
            # A Vertex route gets a token source only when this run calls it: the source
            # is lazy anyway, but a route nobody uses should hold no credential at all.
            uses_gcp = p.auth_style == GCP_ADC and any(
                e.provider == prov_key for e in entries)
            routes[prov_key] = Route(
                name=prov_key, upstream=p.upstream, key=key, auth_style=p.auth_style,
                token_source=make_gcp_token_source(p.gcp_project) if uses_gcp else None,
                gcp_project=p.gcp_project, gcp_location=p.gcp_location,
                thinking_overrides={
                    m.api_id: m.google_thinking_config
                    for m in registry.models.values()
                    if m.provider == prov_key and m.google_thinking_config
                },
            )
            if p.key_env:
                strip.add(p.key_env)

        self.proxy = KeyProxy(routes=routes, run_token=self.run_token,
                              log_path=run_dir / "api_traffic.jsonl")
        self.proxy.start()

        settings = build_settings_json()
        models = build_models_json(registry, providers, self.proxy.base_url, self.run_token)
        settings_text = json.dumps(settings, indent=1)
        models_text = json.dumps(models, indent=1)
        (agent_dir / "settings.json").write_text(settings_text)
        (agent_dir / "models.json").write_text(models_text)
        self.settings_sha256 = sha256_text(settings_text)
        # Hashed with the volatile parts (port, token) masked, so the same registry
        # state always yields the same recorded hash.
        masked = models_text.replace(self.proxy.base_url, "http://proxy").replace(
            self.run_token, "run-token")
        self.models_sha256 = sha256_text(masked)

        self.runtime = PiRuntime(
            run_dir=run_dir,
            agent_dir=agent_dir,
            session_dir=session_dir,
            env_overrides={**PI_ENV, "PI_CODING_AGENT_DIR": str(agent_dir)},
            strip_env=tuple(sorted(strip)),
            strip_env_prefixes=PI_STRIP_ENV_PREFIXES,
            version_line=self.tool_version,
            pi_executable=pi_executable(),
            command_prefix=self.command_prefix,
            on_close=self.proxy.stop,
        )

    def session_factory(self, entry: ModelEntry, setting: str, role: str):
        prov = self.providers[entry.provider]
        # Subjects run at the nominal medium level (per-model thinkingLevelMap pins
        # what "medium" sends); the simulator runs with thinking off.
        thinking = "off" if role == "human_sim" else "medium"
        max_tokens = entry.pi_model_config.get("maxTokens", MAX_TOKENS_DEFAULT)

        def factory(model_api_id: str, system_prompt: str | None = None, cwd=None,
                    tools: str | None = "", timeout_s: int | None = None,
                    **_ignored) -> PiSession:  # harness options Pi has no flag for
            kwargs = {}
            if timeout_s is not None:
                kwargs["timeout_s"] = timeout_s
            return PiSession(
                runtime=self.runtime,
                provider=entry.provider,
                model_api_id=model_api_id,
                system_prompt=system_prompt,
                cwd=cwd,
                tools_enabled=tools is None,  # None = default tool set (code setting)
                thinking=thinking,
                refusal_markers=tuple(prov.refusal_markers),
                max_tokens=max_tokens,
                **kwargs,
            )

        return factory

    def request_meta(self) -> dict:
        return {
            "tool_version": self.tool_version,
            "pi_version_pin": self.pin,
            "pin_overridden": PIN_OVERRIDE_ENV in os.environ,
            "env": dict(PI_ENV),
            "env_stripped_prefixes": list(PI_STRIP_ENV_PREFIXES),
            "proxy": {"port": self.proxy.port, "log": "api_traffic.jsonl"},
            "command_prefix": list(self.command_prefix),
            "settings_json_sha256": self.settings_sha256,
            "models_json_sha256": self.models_sha256,
            "cache_write_ttl": self.cache_write_ttl,
        }

    def close(self) -> None:
        self.runtime.close()


class TextCompletionSpec(PiSpec):
    """A run whose subject is a base model. Everything run-scoped is the Pi
    spec's (the key proxy and its traffic log, and the simulator's Pi sessions in the chat
    setting), but the subject's own calls go to the text-completion endpoint as a framed
    transcript, never through Pi."""

    backend = "text_completion"
    thinking_label = "none (base model)"

    def session_factory(self, entry: ModelEntry, setting: str, role: str):
        if role != "subject":
            return super().session_factory(entry, setting, role)
        cc = entry.completion_config
        # The essay setting uses the document frame, chat the transcript frame.
        self._frame = "document" if setting == "essay" else "transcript"
        frame = self._frame
        record = self.runtime.run_dir / "text_sessions" / "assistant.jsonl"

        def factory(model_api_id: str, timeout_s: int | None = None,
                    **_chat_only) -> TextCompletionSession:
            kwargs = {"timeout_s": timeout_s} if timeout_s is not None else {}
            return TextCompletionSession(
                base_url=f"{self.proxy.base_url}/{entry.provider}",
                token=self.run_token,
                provider=entry.provider,
                model_api_id=model_api_id,
                record_path=record,
                max_tokens=int(cc.get("max_tokens", TEXT_MAX_TOKENS_DEFAULT)),
                sampling=dict(cc.get("sampling") or {}),
                on_close=self.runtime.close,
                frame=frame,
                **kwargs,
            )

        return factory

    def request_meta(self) -> dict:
        # Spread last into meta.request_config, so these replace the harness's top-level
        # system-prompt hash: no system prompt reaches a base model.
        return {
            **super().request_meta(),
            "system_prompt_sha256": None,
            "system_prompt_template_sha256": None,
            "frame": (DOCUMENT_FRAME_DESCRIPTION if getattr(self, "_frame", "") == "document"
                      else FRAME_DESCRIPTION),
            "frame_sha256": (DOCUMENT_FRAME_SHA256 if getattr(self, "_frame", "") == "document"
                             else FRAME_SHA256),
        }


def resolve_backend(
    backend: str,
    run_dir: Path,
    subject: ModelEntry,
    entries: tuple[ModelEntry, ...] = (),
    registry: ModelRegistry | None = None,
    providers: ProviderRegistry | None = None,
    command_prefix: tuple[str, ...] = (),
):
    """One spec per run. `entries` lists every model the run will call (subject +
    simulator) so key preflight covers both. `command_prefix` wraps the pi process (the
    Seatbelt sandbox in the sandboxed code setting)."""
    if backend == "pi":
        from ..config import load_model_registry
        registry = registry or load_model_registry()
        providers = providers or load_provider_registry()
        cls = (TextCompletionSpec
               if providers[subject.provider].api == TEXT_COMPLETIONS_API else PiSpec)
        return cls(Path(run_dir), subject, tuple(entries) or (subject,),
                   registry, providers, command_prefix=command_prefix)
    raise BackendError(f"backend {backend!r} is not resolvable; the only backend is 'pi'")
