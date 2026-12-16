"""Configuration: the packaged registry and design, plus the user's own `aic.yaml`.

Three layers, read in this order and merged:

1. **The registry** (`data/registry/models.yaml`, `providers.yaml`): every model the
   paper collected, how it was reached, its list prices and thinking settings; and every
   vendor endpoint. Each model names the route the paper used (`provider`, `api_id`) and,
   where one exists, a `direct:` alternative for people with a vendor's own API key.
2. **The design** (`data/design.yaml`): the paper's stopping rules and limits. Every
   field can be overridden; a run whose design differs from the paper's is recorded as
   `track: custom` so it is never mistaken for a reproduction.
3. **`aic.yaml`** (written by `aic init`): the user's matrix, route, spend caps and any
   models, providers or seeds they add or change. Every key is checked; a typo is an
   error, not a silent default.

No field anywhere holds a secret. Providers name the *environment variable* their key is
read from (`key_env`); a config value that looks like a key is rejected on load.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .paths import DATA_DIR, REGISTRY_DIR

Role = Literal["subject", "human_sim", "test"]
Route = Literal["paper", "direct"]
Setting = Literal["chat", "code", "essay"]

DEFAULT_CONFIG_NAME = "aic.yaml"

# Strings that look like credentials. A config must name the variable a key lives in,
# never the key itself.
_KEYLIKE = re.compile(
    r"\b(sk-(ant-|proj-|or-)?[A-Za-z0-9_\-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,}"
    r"|ghp_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|ABSK[A-Za-z0-9+/=]{30,})"
)
_SECRET_FIELDS = {"api_key", "apikey", "key", "token", "password", "secret", "bearer"}


class ConfigError(ValueError):
    """A configuration file is malformed, unsafe or refers to something unknown."""


def reject_secrets(obj, where: str) -> None:
    """Walk a loaded YAML tree and refuse key-shaped values or secret-named fields."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in _SECRET_FIELDS:
                raise ConfigError(
                    f"{where}: field {k!r} would hold a secret. Configs name the "
                    f"environment variable instead (key_env: MY_KEY_VAR)."
                )
            reject_secrets(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            reject_secrets(v, f"{where}[{i}]")
    elif isinstance(obj, str) and _KEYLIKE.search(obj):
        raise ConfigError(f"{where}: this value looks like an API key. Put the key in an "
                          f"environment variable and name the variable instead.")


# --------------------------------------------------------------------------- registry

class DirectRoute(BaseModel):
    """The same model reached through its vendor's own API (or an aggregator)."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    api_id: str
    input_per_mtok: float | None = None
    output_per_mtok: float | None = None
    cached_input_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None
    # Merged over the model's pi_model_config on this route (e.g. Anthropic's own API
    # needs adaptive thinking forced for Claude 4.6 and later).
    pi_model_config: dict = Field(default_factory=dict)
    notes: str = ""


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    api_id: str
    # A key into providers.yaml: the route this row is reached through.
    provider: str
    input_per_mtok: float
    output_per_mtok: float
    # Explicit vendor cache prices. When omitted, `pricing` falls back to Anthropic's
    # multiplier convention (reads 0.1x input, writes 1.25x for a 5-minute TTL).
    cached_input_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None
    role: Role = "subject"
    # Display name, for docs and the study-design page.
    label: str = ""
    # Which settings this model was collected in (the small models have no code setting).
    settings: list[Setting] = Field(default_factory=lambda: ["chat", "code", "essay"])
    # Merged into this model's entry in the generated Pi models.json: reasoning,
    # contextWindow, maxTokens, thinkingLevelMap, compat.
    pi_model_config: dict = Field(default_factory=dict)
    # Base models only (provider api "text-completions"): `max_tokens` per reply, and
    # `sampling`, sent only when the weights come with no sampling settings of their own.
    completion_config: dict = Field(default_factory=dict)
    # Hugging Face revision the served weights must be loaded from (self-hosted models).
    weights_revision: str | None = None
    # Gemini only: the proxy replaces the `thinkingConfig` Pi sends for this model with
    # this value and logs both. Pi 0.84.4 sends a thinking *budget* for model ids it does
    # not know, which Gemini 4 rejects; the value here is the vendor's default level.
    google_thinking_config: dict | None = None
    # The route the paper used is the row itself; `direct` is the alternative.
    direct: DirectRoute | None = None
    # Which route this entry currently resolves to (set by `load_model_registry`).
    route: Route = "paper"
    pricing_notes: str = ""
    notes: str = ""


class ModelRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: dict[str, ModelEntry]

    def __getitem__(self, key: str) -> ModelEntry:
        try:
            return self.models[key]
        except KeyError:
            raise ConfigError(
                f"unknown model {key!r}; known: {', '.join(sorted(self.models))}"
            ) from None

    def __contains__(self, key: str) -> bool:
        return key in self.models

    def subjects(self) -> list[ModelEntry]:
        return [m for m in self.models.values() if m.role == "subject"]

    def by_role(self, role: Role) -> list[ModelEntry]:
        return [m for m in self.models.values() if m.role == role]


class ProviderEntry(BaseModel):
    """One endpoint the agent can talk to, through the local key proxy."""

    model_config = ConfigDict(extra="forbid")

    key: str
    # The names the identity system prompt fills in ("You are {assistant_name}, an AI
    # assistant made by {vendor_name}.").
    vendor_name: str
    assistant_name: str
    # Environment variable the key proxy reads the real key from; None for keyless local
    # servers, which get `placeholder_key` instead.
    key_env: str | None = None
    placeholder_key: str | None = None
    # Pi API dialect ("anthropic-messages", "openai-responses", "openai-completions",
    # "google-generative-ai", "google-vertex", "bedrock-converse-stream"), or
    # "text-completions" for base models (not a Pi dialect; see backends.text_completion).
    api: str
    # Real base URL the key proxy forwards to.
    upstream: str
    # How the proxy presents the key upstream. "gcp-adc" (Vertex AI) has no key: the
    # proxy mints short-lived tokens from the user's Google application-default
    # credentials and sends them with the billing project below.
    auth_style: Literal["bearer", "x-api-key", "x-goog-api-key", "gcp-adc"] = "bearer"
    # Vertex only. The project id is never written in a file: `gcp_project_env` names
    # the environment variable that holds it.
    gcp_project_env: str | None = None
    gcp_location: str | None = None
    # Provider-level Pi compat flags (e.g. thinkingFormat) for models.json.
    compat: dict = Field(default_factory=dict)
    # Substrings that mark a vendor content-filter refusal in Pi's error text or raw stop
    # reason (matched lowercased).
    refusal_markers: list[str] = Field(default_factory=list)
    # True for routes the authors have not run (the direct vendor routes).
    untested: bool = False
    notes: str = ""

    @property
    def gcp_project(self) -> str | None:
        return os.environ.get(self.gcp_project_env) if self.gcp_project_env else None

    @property
    def account(self) -> str | None:
        """Who pays for calls on this route: the key variable, the Google Cloud project
        variable, or None for keyless local servers."""
        if self.auth_style == "gcp-adc":
            return f"gcp:{self.gcp_project_env or 'project'}"
        return self.key_env


class ProviderRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: dict[str, ProviderEntry]
    pi_package: str = "@earendil-works/pi-coding-agent"
    pi_version_pin: str = "0.84.4"

    def __getitem__(self, key: str) -> ProviderEntry:
        try:
            return self.providers[key]
        except KeyError:
            raise ConfigError(f"unknown provider {key!r}") from None

    def __contains__(self, key: str) -> bool:
        return key in self.providers


# --------------------------------------------------------------------------- design

class RunConfig(BaseModel):
    """The stopping rules and limits one run is collected under.

    The defaults come from the paper's design (`data/design.yaml`); see
    docs/study_design.md.
    """

    model_config = ConfigDict(extra="forbid")

    # Kept as a field so every run's meta.json says which agent ran it.
    backend: Literal["pi"] = "pi"
    # "paper" when every design field equals the paper's design; "custom" otherwise.
    track: Literal["paper", "custom"] = "paper"
    # Which route each model resolves to.
    route: Route = "paper"
    # Code setting: what this counts is set by `code_target_counts` (below).
    target_output_tokens: int
    max_assistant_turns: int
    # Chat's own token target, a backstop against a very verbose model: the turn cap is
    # meant to bind in chat, so that the number of turns never encodes how much a model
    # talks.
    chat_target_output_tokens: int | None = None
    human_sim_max_tokens: int
    # Written into the generated models.json as each subject's maxTokens.
    assistant_max_tokens_chat: int
    # Spend limit for one run: a run that reaches it ends as `budget_cap`, keeping every
    # completed turn.
    max_usd_per_run: float
    # Cumulative ceiling per paying account (one key variable, or one Google Cloud
    # project). No default on purpose: a paid run refuses to start without one.
    spend_cap_usd: float | None = None
    # Per-account caps that override `spend_cap_usd`, keyed by account name (the key
    # variable, e.g. ANTHROPIC_API_KEY, or "gcp:<project variable>").
    spend_caps: dict[str, float] = Field(default_factory=dict)
    concurrency: int = 1
    # Wall-clock cap on one code-setting agent episode (one human turn, many tool calls).
    # Not a stall detector: set once at spawn. The per-run budget is what stops an
    # episode that does not stop on its own; this only bounds a stuck one.
    code_turn_timeout_s: int = 14400
    # Sessions per code run over one persisting workspace. Each session closes with the
    # fixed handoff request (the agent writes MEMORY.md); later ones open with the fixed
    # recap request against a fresh simulator. The paper used 1.
    code_sessions: int = Field(default=1, ge=1)
    # "always": even a one-session run closes on the handoff turn and snapshots
    # MEMORY.md, so it can be extended in place later. The paper used "always" (set in
    # data/design.yaml); this field default is only for configs built by hand.
    code_handoff: Literal["multi_session_only", "always"] = "multi_session_only"
    # What the code setting's token target counts. "turn_final_prose_est" is the prose
    # the study collects, estimated from each reply's length; "all_output_tokens" counts
    # tool calls and thinking too (with it the target binds after two or three turns).
    code_target_counts: Literal["turn_final_prose_est", "all_output_tokens"] = "turn_final_prose_est"

    def target_output_tokens_for(self, setting: str) -> int:
        if setting == "chat" and self.chat_target_output_tokens is not None:
            return self.chat_target_output_tokens
        return self.target_output_tokens

    def cap_for(self, account: str) -> float | None:
        return self.spend_caps.get(account, self.spend_cap_usd)


# The fields that define the paper's design; changing any of them makes a run "custom".
DESIGN_FIELDS = (
    "target_output_tokens", "max_assistant_turns", "chat_target_output_tokens",
    "human_sim_max_tokens", "assistant_max_tokens_chat", "code_sessions", "code_handoff",
    "code_target_counts",
)


def _design_file() -> dict:
    return yaml.safe_load((DATA_DIR / "design.yaml").read_text())


def paper_design() -> dict:
    """The paper's design fields (stopping rules), as in data/design.yaml."""
    return dict(_design_file()["design"])


def load_run_config(overrides: dict | None = None) -> RunConfig:
    """The paper's design and limits, with `overrides` applied on top.

    `track` is derived, never taken from the caller: any difference from the paper's
    design fields marks the run custom.
    """
    if overrides is None and _ACTIVE is not None:
        return _ACTIVE.run_config()
    raw = _design_file()
    base = {**raw["design"], **raw["limits"]}
    merged = {**base, **{k: v for k, v in (overrides or {}).items() if v is not None}}
    merged.pop("track", None)
    custom = any(merged.get(f) != raw["design"].get(f) for f in DESIGN_FIELDS)
    return RunConfig(**merged, track="custom" if custom else "paper")


# --------------------------------------------------------------------------- loaders

def _read_yaml(path: Path) -> dict:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    reject_secrets(raw, str(path))
    return raw


# The user's configuration, once the CLI (or a script) has called `activate`. The
# harness loads registries without arguments in many places; with a config active those
# calls see the user's route and additions rather than the packaged defaults.
_ACTIVE: UserConfig | None = None


def activate(user_config: UserConfig | None) -> None:
    """Make `user_config` the one that argument-less registry loads resolve to."""
    global _ACTIVE
    _ACTIVE = user_config
    from . import pricing, seeds
    pricing.reset_cache()
    seeds.use_extra_seeds(user_config.seeds if user_config else {})


def load_model_registry(path: Path | None = None, route: Route | None = None,
                        extra: dict | None = None) -> ModelRegistry:
    """The model registry, resolved to one route.

    `route="direct"` moves every model that has a `direct:` block onto its vendor's own
    API (provider, id and, when given, prices). Models without one (the self-hosted
    models) keep the route they have. `extra` adds or overrides rows (the `models:`
    block of aic.yaml).
    """
    if path is None and route is None and extra is None and _ACTIVE is not None:
        route, extra = _ACTIVE.route, _ACTIVE.models
    route = route or "paper"
    raw = dict(_read_yaml(path or REGISTRY_DIR / "models.yaml")["models"])
    for key, entry in (extra or {}).items():
        raw[key] = {**raw.get(key, {}), **entry}
    models: dict[str, ModelEntry] = {}
    for key, entry in raw.items():
        m = ModelEntry(key=key, **entry)
        if route == "direct" and m.direct is not None:
            d = m.direct
            update: dict = {"provider": d.provider, "api_id": d.api_id, "route": "direct",
                            "pi_model_config": {**m.pi_model_config, **d.pi_model_config}}
            for f in ("input_per_mtok", "output_per_mtok", "cached_input_per_mtok",
                      "cache_write_per_mtok"):
                if getattr(d, f) is not None:
                    update[f] = getattr(d, f)
            m = m.model_copy(update=update)
        models[key] = m
    return ModelRegistry(models=models)


def load_provider_registry(path: Path | None = None,
                           extra: dict | None = None) -> ProviderRegistry:
    if path is None and extra is None and _ACTIVE is not None:
        extra = _ACTIVE.providers
    raw = _read_yaml(path or REGISTRY_DIR / "providers.yaml")
    provs = dict(raw["providers"])
    for key, entry in (extra or {}).items():
        provs[key] = {**provs.get(key, {}), **entry}
    providers = {key: ProviderEntry(key=key, **entry) for key, entry in provs.items()}
    pi = raw.get("pi") or {}
    return ProviderRegistry(
        providers=providers,
        pi_package=pi.get("package", "@earendil-works/pi-coding-agent"),
        pi_version_pin=pi.get("version_pin", "0.84.4"),
    )


# --------------------------------------------------------------------------- aic.yaml

SeedSel = Literal["all"] | list[str]


class MatrixSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[str]
    settings: list[Setting] = Field(default_factory=lambda: ["chat", "code", "essay"])
    # Per setting: "all", or a list of seed ids. Missing = the paper's seeds.
    seeds: dict[Setting, SeedSel] = Field(default_factory=dict)
    # Per setting: repetition numbers. Missing = the paper's (chat and code [1];
    # essay 1-10).
    reps: dict[Setting, list[int]] = Field(default_factory=dict)


class SpendSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cap_usd: float | None = None
    caps: dict[str, float] = Field(default_factory=dict)
    max_usd_per_run: float | None = None
    # Bounds one `aic run` invocation (launches, not the key's history).
    max_total_usd: float | None = None


class UserConfig(BaseModel):
    """`aic.yaml`."""

    model_config = ConfigDict(extra="forbid")

    runs_root: str = "runs"
    route: Route = "paper"
    human_sim: str = "human-sim"
    matrix: MatrixSpec | None = None
    # Overrides of the paper's design (any RunConfig field); empty = the paper's design.
    design: dict = Field(default_factory=dict)
    spend: SpendSpec = Field(default_factory=SpendSpec)
    # Added or changed registry rows, merged over the packaged ones.
    models: dict[str, dict] = Field(default_factory=dict)
    providers: dict[str, dict] = Field(default_factory=dict)
    # Extra seed files, merged over the packaged seeds:
    # {chat: topics.json, code: repos.json, essay: essays_dir/}.
    seeds: dict[Setting, str] = Field(default_factory=dict)

    @field_validator("design")
    @classmethod
    def _known_design_fields(cls, v: dict) -> dict:
        unknown = set(v) - set(RunConfig.model_fields) - {"track"}
        if unknown:
            raise ValueError(f"unknown design fields: {sorted(unknown)}")
        return v

    def run_config(self, **cli_overrides) -> RunConfig:
        o = dict(self.design)
        o["route"] = self.route
        if self.spend.cap_usd is not None:
            o["spend_cap_usd"] = self.spend.cap_usd
        if self.spend.caps:
            o["spend_caps"] = self.spend.caps
        if self.spend.max_usd_per_run is not None:
            o["max_usd_per_run"] = self.spend.max_usd_per_run
        o.update({k: v for k, v in cli_overrides.items() if v is not None})
        return load_run_config(o)

    def model_registry(self) -> ModelRegistry:
        return load_model_registry(route=self.route, extra=self.models)

    def provider_registry(self) -> ProviderRegistry:
        return load_provider_registry(extra=self.providers)


def load_user_config(path: Path | str | None = None) -> UserConfig:
    """Read aic.yaml; with no file, the defaults (paper route, paper design, no cap)."""
    p = Path(path) if path is not None else Path(DEFAULT_CONFIG_NAME)
    if not p.exists():
        if path is not None:
            raise ConfigError(f"{p} does not exist (write one with `aic init`)")
        return UserConfig()
    raw = _read_yaml(p)
    try:
        return UserConfig(**raw)
    except Exception as e:  # pydantic's message names the field
        raise ConfigError(f"{p}: {e}") from e
