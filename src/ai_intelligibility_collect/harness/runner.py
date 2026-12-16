"""Run-matrix orchestrator: expand the matrix, execute the cells, keep the ledger.

This is a single Python process driving the harness in-process, serially by default
(`concurrency: 1`).

The design rests on these behaviours:

* **Idempotence.** A cell whose `meta.json` already reports a terminal outcome
  (`complete`, `refusal`, `budget_cap`) is skipped. Refusal and budget-cap are *outcomes*,
  not failures. Re-running them would spend tokens to reproduce a result already recorded
  and would silently replace real data. `running` and `error` are retried, up to
  `MAX_ATTEMPTS`, with the previous directory retired to `*.failed-<ts>` rather than
  deleted, because a partial transcript is evidence about what went wrong.
* **Usage limits are not failures.** A run can stop simply because a provider's rate
  limit or quota was hit. Those attempts do not count against the retry cap; otherwise
  an afternoon of throttling would permanently mark healthy cells as failed. The
  orchestrator sleeps until the window reopens (from the reset time the error carried
  when there is one, otherwise 15/30/60-minute backoff) and re-runs the cell. Every
  incident is logged to `runs/limit_incidents.csv`.
* **The sandbox check is the launcher's job.** `AIC_SANDBOXED=1` is set here, once, and
  only after the canary attestation (`aic canary`) has been confirmed against the
  installed agent and the policy about to be written (the platform sandbox module's
  `require_sandbox`). A matrix containing code cells refuses to start otherwise.
* **Preflight before the first cell.** A matrix that will fail on cell 1 for want of an
  exported key should fail before it starts: `preflight()` checks the pinned agent, the
  key env var of every provider the matrix will call, and that a key proxy binds and
  turns away requests that do not carry its run token. It sends nothing upstream.
* **The spend cap is checked for Bedrock cells, before anything else.** One bearer
  token bills an AWS account and nothing on that side protects you, so the harness is
  the only spend guard. A matrix whose cells resolve to
  `key_env: AWS_BEARER_TOKEN_BEDROCK` refuses to start without an explicit
  `spend_cap_usd`. It also refuses if the key's billing so far (the spend ledger,
  cumulative across every runs-root that ever existed) plus this matrix's projection
  would pass the cap, and it re-checks before every individual cell. This check runs
  *before* the key check, so the first refusal you see is about money rather than
  about exported keys.
* **A second, separate cap for Google Cloud.** Vertex providers (`auth_style: gcp-adc`)
  bill a GCP project, not the Bedrock key, so they have their own account in the spend
  ledger and their own cap (`gcp_spend_cap_usd`), enforced the same way. A chat or code
  cell with a Gemini subject bills both accounts (the subject on GCP, the simulator on
  Bedrock) and has to fit under both caps. Each account's ledger rows record only its
  own part of the cell's cost.
"""
from __future__ import annotations

import csv
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

from ..backends.base import BackendError, ModelUnavailable, UsageLimit
from ..config import (
    ModelRegistry,
    ProviderRegistry,
    RunConfig,
    load_model_registry,
    load_provider_registry,
    load_run_config,
)
from ..schema import RunMeta, Setting, meta_path
from .sandbox import platform_fence

# Two automatic re-runs per cell, as specified; a third failure is a real problem that
# wants a human, not another $2 of tokens.
MAX_ATTEMPTS = 3

# Used only when a usage limit arrives with no machine-readable reset time.
BACKOFF_MINUTES = (15, 30, 60)

TERMINAL_STATUSES = frozenset({"complete", "refusal", "budget_cap"})

# Settings whose runs call the human simulator. An essay run is one assignment and one
# reply, so its cells neither bill nor need the simulator's model.
SIMULATED_SETTINGS = frozenset({"chat", "code"})

# Planning figure for one essay's output tokens, visible text plus thinking (~950 visible
# tokens for a 700-word essay plus thinking). Each essay matrix overrides it with
# `essay_output_tokens_estimate`, its model's output measured in a short test run.
ESSAY_OUTPUT_TOKENS_ESTIMATE = 2_500
# System prompt plus the longest assignment (e02, 548 characters), rounded up.
ESSAY_INPUT_TOKENS_ESTIMATE = 400

LEDGER_COLUMNS = (
    "run_id", "setting", "model_key", "seed_id", "rep", "track",
    "status", "stop_cause", "turns", "output_tokens", "usd_estimate",
    "wall_secs", "attempts", "limit_pauses", "finished_at", "error",
)
LIMIT_COLUMNS = (
    "run_id", "hit_at", "resumed_at", "paused_secs", "reset_source", "detail",
)

# What a spend-ledger row carries when the spend had no runs-root at all (a model
# check). Spelled out so "no root" never reads as "forgotten".
NO_RUNS_ROOT = "(none)"

SPEND_COLUMNS = (
    "run_id", "model_key", "account", "runs_root", "status", "usd_estimate", "finished_at",
)


def fmt_usd(x: float) -> str:
    """Show enough digits to be meaningful. A $0.002 cap rendered as "$0.00" reads like a
    bug rather than a setting, which matters because these lines are your only
    view of the spend limits."""
    return f"${x:,.2f}" if abs(x) >= 1 else f"${x:.4f}"


def utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class Cell:
    """One (setting, model, seed, repeat) condition — a single run."""

    setting: Setting
    model_key: str
    seed_id: str
    rep: int = 1

    @property
    def run_id(self) -> str:
        return f"{self.setting}-{self.model_key}-{self.seed_id}-r{self.rep}"


@dataclass
class Matrix:
    cells: list[Cell]
    concurrency: int | None = None
    max_total_usd: float | None = None
    # Design values the matrix itself pins (None keeps the config's). They beat the
    # command line, so a matrix cannot be collected under different numbers by accident.
    code_sessions: int | None = None
    code_handoff: str | None = None
    target_output_tokens: int | None = None
    chat_target_output_tokens: int | None = None
    max_assistant_turns: int | None = None
    # Essay cells only: the per-essay output tokens the cost projection assumes.
    essay_output_tokens_estimate: int | None = None
    notes: str = ""


def _dedupe(cells: list[Cell]) -> list[Cell]:
    """Deterministic order, no duplicates: the same matrix must always expand to the same
    sequence, or "skip what is done" stops being reproducible."""
    seen: set[str] = set()
    out = []
    for c in cells:
        if c.run_id not in seen:
            seen.add(c.run_id)
            out.append(c)
    return out


def paper_matrix_defaults() -> dict:
    """The seeds and reps the paper collected, per setting (data/design.yaml)."""
    from ..paths import DATA_DIR
    return yaml.safe_load((DATA_DIR / "design.yaml").read_text())["matrix"]


def expand_matrix(models: list[str], settings: list[str],
                  seeds: dict | None = None, reps: dict | None = None,
                  registry: ModelRegistry | None = None) -> list[Cell]:
    """settings x models x seeds x reps, skipping settings a model was never collected in.

    A setting missing from `seeds`/`reps` gets the paper's; `"all"` means every seed of
    that setting (the packaged ones plus any from aic.yaml).
    """
    from ..seeds import load_chat_seeds, load_code_seeds, load_essay_seeds

    defaults = paper_matrix_defaults()
    registry = registry or load_model_registry()
    every = {"chat": load_chat_seeds, "code": load_code_seeds, "essay": load_essay_seeds}
    cells: list[Cell] = []
    for setting in settings:
        sel = (seeds or {}).get(setting, defaults["seeds"][setting])
        seed_ids = sorted(every[setting]()) if sel == "all" else list(sel)
        known = every[setting]()
        unknown = [x for x in seed_ids if x not in known]
        if unknown:
            raise ValueError(f"unknown {setting} seeds {unknown}; known: {sorted(known)}")
        for model_key in models:
            if setting not in registry[model_key].settings:
                continue
            for seed_id in seed_ids:
                for rep in (reps or {}).get(setting, defaults["reps"][setting]):
                    cells.append(Cell(setting, model_key, seed_id, int(rep)))
    return _dedupe(cells)


def load_matrix(path: Path) -> Matrix:
    """Read a matrix file: an explicit `cells:` list, a `cross_product:` of settings x
    models x seeds x reps, or both (handy for re-running a few stragglers)."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    cells: list[Cell] = []

    cross = raw.get("cross_product")
    if cross:
        reps = cross.get("reps", [1])
        for setting in cross["settings"]:
            seeds = cross["seeds"][setting] if isinstance(cross["seeds"], dict) else cross["seeds"]
            for model_key in cross["models"]:
                for seed_id in seeds:
                    for rep in reps:
                        cells.append(Cell(setting, model_key, seed_id, int(rep)))

    for entry in raw.get("cells", []) or []:
        cells.append(Cell(
            entry["setting"], entry["model_key"], entry["seed_id"], int(entry.get("rep", 1))
        ))

    return Matrix(
        cells=_dedupe(cells),
        concurrency=raw.get("concurrency"),
        max_total_usd=raw.get("max_total_usd"),
        code_sessions=raw.get("code_sessions"),
        code_handoff=raw.get("code_handoff"),
        target_output_tokens=raw.get("target_output_tokens"),
        chat_target_output_tokens=raw.get("chat_target_output_tokens"),
        max_assistant_turns=raw.get("max_assistant_turns"),
        essay_output_tokens_estimate=raw.get("essay_output_tokens_estimate"),
        notes=raw.get("notes", ""),
    )


def read_meta(cell: Cell, runs_root: Path | None) -> dict | None:
    path = meta_path(cell.setting, cell.model_key, cell.seed_id, cell.rep, root=runs_root)
    if not path.exists():
        return None
    import json
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def cell_is_done(cell: Cell, runs_root: Path | None,
                 required_sessions: int = 1) -> tuple[bool, str | None]:
    meta = read_meta(cell, runs_root)
    if meta is None:
        return False, None
    status = meta.get("status")
    done = status in TERMINAL_STATUSES
    # A complete code run with fewer sessions than the matrix asks for is
    # not done — it is extendable, and run_code_session resumes it in place. A run with
    # no session blocks (never closed on the handoff) also comes back not-done; the
    # harness then refuses loudly rather than silently re-collecting it.
    if (done and status == "complete" and cell.setting == "code"
            and required_sessions > 1):
        recorded = len(meta.get("sessions") or []) or 1
        done = recorded >= required_sessions
    return done, status


class Ledger:
    """Append-only CSV of finished runs, written after every cell.

    Written incrementally rather than at the end because a collection can be
    interrupted by usage limits: a ledger that only materialises on a clean exit would
    be empty exactly when it is most needed.
    """

    def __init__(self, path: Path, columns: Iterable[str] = LEDGER_COLUMNS) -> None:
        # The file is created on the first row, so a refused run leaves nothing behind.
        self.path = Path(path)
        self.columns = list(columns)

    def append(self, row: dict) -> None:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(self.columns)
        with self.path.open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([row.get(c, "") for c in self.columns])


@dataclass
class CellOutcome:
    cell: Cell
    status: str
    stop_cause: str | None = None
    turns: int = 0
    output_tokens: int = 0
    usd_estimate: float = 0.0
    # The simulator's share of `usd_estimate`, kept apart because a cell whose subject
    # bills Google Cloud still bills its simulator to Bedrock.
    usd_human_sim: float = 0.0
    wall_secs: float = 0.0
    attempts: int = 0
    limit_pauses: int = 0
    error: str | None = None
    skipped: bool = False


def _ledger_row(o: CellOutcome, track: str) -> dict:
    return {
        "run_id": o.cell.run_id, "setting": o.cell.setting, "model_key": o.cell.model_key,
        "seed_id": o.cell.seed_id, "rep": o.cell.rep, "track": track,
        "status": o.status, "stop_cause": o.stop_cause or "", "turns": o.turns,
        "output_tokens": o.output_tokens, "usd_estimate": round(o.usd_estimate, 6),
        "wall_secs": round(o.wall_secs, 1), "attempts": o.attempts,
        "limit_pauses": o.limit_pauses, "finished_at": utcnow(), "error": (o.error or "")[:300],
    }


def _pause_seconds(
    err: UsageLimit, pause_index: int, now: Callable[[], float] = time.time
) -> tuple[float, str]:
    """How long to wait, and where the number came from.

    `resets_at_epoch` is preferred whenever the error carried one — it is the actual
    reopening time rather than a guess. A small cushion is added because a window that
    reopens at T is not reliably serving at T. A reset time already in the past means it is
    stale, so it falls through to backoff rather than resolving to "don't wait at all".
    """
    if err.resets_at_epoch:
        remaining = err.resets_at_epoch - now() + 60
        if remaining > 0:
            return remaining, "reported reset time"
    # A provider that says "wait" without saying until when, but whose window is known:
    # Bedrock's per-minute throttle (ai_intelligibility_collect.backends.pi.BEDROCK_PER_MINUTE_BACKOFF_S).
    if getattr(err, "backoff_s", None):
        return float(err.backoff_s), f"provider backoff({err.backoff_s:g}s)"
    minutes = BACKOFF_MINUTES[min(pause_index, len(BACKOFF_MINUTES) - 1)]
    return minutes * 60.0, f"backoff({minutes}m)"


# --- the spend guard ---------------------------------------------------------------------

class SpendCapRequired(BackendError):
    """Paid work was asked for with no spend cap for its account, or with one the
    account's cumulative ledger has already used up. Never retryable: it is a decision,
    not a fault."""


class SpendLedger:
    """Append-only record of everything ever billed, per paying account.

    An *account* is what pays for a call: the name of a key variable (for example
    `ANTHROPIC_API_KEY` or `AWS_BEARER_TOKEN_BEDROCK`), or `gcp:<project variable>` for
    Vertex AI. Rows never hold a key, only its variable's name.

    The ledger lives in the user's state folder, outside every runs-root, because the
    thing a cap bounds is the account, not one collection: a short test run in /tmp and a
    full matrix in runs/ come off the same key, and a cap that saw only one of them would not
    be a cap. The numbers are list-price estimates (`pricing`); the vendor's billing page
    is the record of what was actually charged.
    """

    def __init__(self, path: Path | None = None) -> None:
        from ..paths import spend_ledger_path
        self.path = Path(path) if path is not None else spend_ledger_path()
        # Created on first append, not here: every spend check reads the total, and a dry
        # run should not leave an empty ledger behind.
        self._ledger: Ledger | None = None

    def total_usd(self, account: str | None = None) -> float:
        """Everything on record (for one account, when given). A malformed row is
        skipped rather than read as zero: under-reading this file costs money."""
        if not self.path.exists():
            return 0.0
        total = 0.0
        with self.path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if account is not None and row.get("account") != account:
                    continue
                try:
                    total += float(row.get("usd_estimate") or 0.0)
                except (TypeError, ValueError):
                    continue
        return total

    def append(self, run_id: str, model_key: str, account: str, status: str, usd: float,
               runs_root: str | Path | None) -> None:
        """`runs_root` has no default on purpose: a caller must say where the run was
        written, or `None` for spend that produced no run (a model check)."""
        if self._ledger is None:
            self._ledger = Ledger(self.path, columns=SPEND_COLUMNS)
        self._ledger.append({
            "run_id": run_id, "model_key": model_key, "account": account,
            "runs_root": NO_RUNS_ROOT if runs_root is None else str(runs_root),
            "status": status,
            "usd_estimate": round(float(usd), 6), "finished_at": utcnow(),
        })


def account_of(model_key: str, registry: ModelRegistry,
               providers: ProviderRegistry | None = None) -> str | None:
    """Who pays for calls to `model_key` (None for free local models)."""
    providers = providers or load_provider_registry()
    entry = registry[model_key]
    if entry.input_per_mtok == 0 and entry.output_per_mtok == 0:
        return None
    return providers[entry.provider].account


@dataclass(frozen=True)
class SpendReport:
    """What the spend check found for one account, printed and returned so tests can read
    it."""

    account: str
    cap_usd: float
    already_billed_usd: float
    projected_usd: float
    models: tuple[str, ...]
    ledger_name: str = "spend.csv"

    @property
    def headroom_usd(self) -> float:
        return self.cap_usd - self.already_billed_usd - self.projected_usd

    def lines(self) -> list[str]:
        return [
            f"spend check · {self.account} · cap {fmt_usd(self.cap_usd)}",
            f"    billed to date  {fmt_usd(self.already_billed_usd)}  ({self.ledger_name})",
            f"    projected here  {fmt_usd(self.projected_usd)}  "
            f"for {', '.join(self.models)}",
            f"    headroom        {fmt_usd(self.headroom_usd)}",
        ]


def enforce_spend_caps(
    projections: dict[str, tuple[float, set[str]]],
    cfg: RunConfig,
    spend_ledger: SpendLedger | None = None,
) -> dict[str, SpendReport]:
    """Refuse to start unless this work fits under every paying account's cap.

    `projections` maps each account to (projected USD, models billed to it). Returns one
    report per account; raises `SpendCapRequired` when an account has no cap or would go
    past it. Free work (no accounts) passes with no cap.
    """
    ledger = spend_ledger or SpendLedger()
    reports: dict[str, SpendReport] = {}
    for account, (projected, models) in sorted(projections.items()):
        cap = cfg.cap_for(account)
        if cap is None:
            raise SpendCapRequired(
                f"{', '.join(sorted(models))} bill {account} and no spend cap is set. "
                f"There is no default on purpose: set `spend: {{cap_usd: ...}}` in "
                f"aic.yaml or pass --spend-cap-usd."
            )
        report = SpendReport(
            account=account, cap_usd=float(cap),
            already_billed_usd=ledger.total_usd(account),
            projected_usd=float(projected), models=tuple(sorted(models)),
            ledger_name=ledger.path.name,
        )
        if report.headroom_usd < 0:
            raise SpendCapRequired(
                f"{account} has already been billed {fmt_usd(report.already_billed_usd)} "
                f"and this work projects {fmt_usd(report.projected_usd)} more, which "
                f"passes its {fmt_usd(report.cap_usd)} cap. Raise the cap deliberately, "
                f"or run less: {ledger.path} is the cumulative record."
            )
        reports[account] = report
    return reports


def enforce_spend_cap(
    model_keys: Iterable[str],
    cfg: RunConfig,
    registry: ModelRegistry,
    projected_usd: float,
    providers: ProviderRegistry | None = None,
    spend_ledger: SpendLedger | None = None,
) -> dict[str, SpendReport]:
    """`enforce_spend_caps` for a set of models whose projection is not split by account
    (a single run, a model check): the whole projection is charged to each account, an
    upper bound."""
    projections: dict[str, tuple[float, set[str]]] = {}
    for key in model_keys:
        account = account_of(key, registry, providers)
        if account is None:
            continue
        usd, models = projections.get(account, (float(projected_usd), set()))
        projections[account] = (usd, models | {key})
    return enforce_spend_caps(projections, cfg, spend_ledger)


def run_cell(
    cell: Cell,
    cfg: RunConfig,
    registry: ModelRegistry,
    runs_root: Path | None,
    track: str,
    limit_log: Ledger,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.time,
    chat_runner: Callable[..., RunMeta] | None = None,
    code_runner: Callable[..., RunMeta] | None = None,
    essay_runner: Callable[..., RunMeta] | None = None,
) -> CellOutcome:
    """Execute one cell to a terminal state, absorbing usage-limit pauses.

    Returns rather than raises for every ordinary failure: the matrix must keep going.
    `ModelUnavailable` is the exception in spirit — it is not retryable, so the cell is
    marked failed immediately instead of burning its three attempts.
    """
    from .chat import run_chat_session
    from .code import run_code_session
    from .essay import run_essay_session

    runners = {
        "chat": chat_runner or run_chat_session,
        "code": code_runner or run_code_session,
        "essay": essay_runner or run_essay_session,
    }

    started = now()
    attempts = 0
    limit_pauses = 0

    while attempts < MAX_ATTEMPTS:
        attempts += 1
        try:
            common = dict(
                model_key=cell.model_key, seed_id=cell.seed_id, rep=cell.rep,
                cfg=cfg, registry=registry, runs_root=runs_root, track=track,
            )
            meta = runners[cell.setting](**common)
            # What THIS invocation spent: an extended run's meta carries the whole run's
            # estimate, but the ledgers (runs and Bedrock key alike) record spend per
            # execution, so the already-billed sessions are subtracted.
            usd_this_invocation = meta.usd_estimate - float(
                meta.usage_totals.get("usd_prior_sessions") or 0.0
            )
            return CellOutcome(
                cell=cell, status=meta.status, stop_cause=meta.stop_cause,
                turns=meta.assistant_turns, output_tokens=meta.total_output_tokens,
                usd_estimate=usd_this_invocation,
                usd_human_sim=min(_human_sim_usd(meta, registry), usd_this_invocation),
                wall_secs=now() - started,
                attempts=attempts, limit_pauses=limit_pauses, error=meta.error,
            )
        except UsageLimit as e:
            # Not the run's fault: do not spend an attempt on it.
            attempts -= 1
            hit_at = utcnow()
            seconds, source = _pause_seconds(e, limit_pauses, now=now)
            limit_pauses += 1
            limit_log.append({
                "run_id": cell.run_id, "hit_at": hit_at, "resumed_at": "",
                "paused_secs": round(seconds, 1), "reset_source": source,
                "detail": str(e)[:300],
            })
            print(f"    usage limit; pausing {seconds / 60:.1f} min ({source})", flush=True)
            sleep(seconds)
            limit_log.append({
                "run_id": cell.run_id, "hit_at": hit_at, "resumed_at": utcnow(),
                "paused_secs": round(seconds, 1), "reset_source": source, "detail": "resumed",
            })
        except ModelUnavailable as e:
            return CellOutcome(
                cell=cell, status="error", stop_cause="error", wall_secs=now() - started,
                attempts=attempts, limit_pauses=limit_pauses,
                error=f"ModelUnavailable: {e}",
            )
        except Exception as e:  # noqa: BLE001 - one bad cell must not stop the matrix
            if attempts >= MAX_ATTEMPTS:
                return CellOutcome(
                    cell=cell, status="error", stop_cause="error", wall_secs=now() - started,
                    attempts=attempts, limit_pauses=limit_pauses,
                    error=f"{type(e).__name__}: {e}",
                )
            print(f"    attempt {attempts}/{MAX_ATTEMPTS} failed: {type(e).__name__}: {e}",
                  flush=True)

    return CellOutcome(
        cell=cell, status="error", stop_cause="error", wall_secs=now() - started,
        attempts=attempts, limit_pauses=limit_pauses, error="exhausted attempts",
    )


def _human_sim_usd(meta: RunMeta, registry: ModelRegistry) -> float:
    """The simulator's part of a run's cost, priced from its own recorded usage.

    Whole-run, like `usage_totals`; for an extended code run (K>1) it includes earlier
    sessions, which is why the caller caps it at what this invocation spent. The split only
    decides which account a cost is booked to, never the total."""
    from .. import pricing

    model_usage = (meta.usage_totals or {}).get("human_sim_model_usage") or {}
    if not model_usage:
        return 0.0
    return pricing.usd_from_model_usage(
        model_usage, registry=registry, fallback_model_key="human-sim",
        cache_write_ttl="5m",
    )


@dataclass(frozen=True)
class PreflightReport:
    """What was checked before the first cell launched; printed, and returned for tests."""

    backend: str
    agent_version: str
    providers: dict[str, str] = field(default_factory=dict)
    proxy: dict = field(default_factory=dict)

    def lines(self) -> list[str]:
        out = [f"preflight · backend={self.backend} · {self.agent_version}"]
        for name, state in sorted(self.providers.items()):
            out.append(f"    {name:<10} {state}")
        if self.proxy:
            out.append(f"    key proxy  bound on port {self.proxy.get('port')}, "
                       f"untokened request -> {self.proxy.get('untokened_status')}, "
                       f"unknown route -> {self.proxy.get('unknown_route_status')}")
        return out


def preflight(
    cells: Iterable[Cell],
    cfg: RunConfig,
    registry: ModelRegistry,
    providers: ProviderRegistry | None = None,
    human_sim_key: str = "human-sim",
) -> PreflightReport:
    """Check what the whole matrix depends on, before any of it runs.

    Three things, all free: the installed agent matches the pin; every provider the matrix
    will call has its key env var exported (the simulator's provider included, which is
    easy to forget because no cell names it); and a key proxy can bind loopback and
    refuses a request that does not carry its run token. Deliberately **no upstream
    traffic**: a request that reached a vendor would cost money and prove nothing that
    a short test run does not.
    """
    import tempfile

    import httpx

    from ..backends.keyproxy import KeyProxy, Route
    from ..backends.providers import (
        GCP_ADC,
        MissingProviderKey,
        assert_pi_pin,
        gcp_credentials_problem,
        pi_version_line,
    )

    providers = providers or load_provider_registry()
    assert_pi_pin(providers)  # raises BackendError naming the install command

    states: dict[str, str] = {}
    cells = list(cells)
    needs_sim = any(c.setting in SIMULATED_SETTINGS for c in cells)
    for model_key in sorted({c.model_key for c in cells}
                            | ({human_sim_key} if needs_sim else set())):
        entry = registry[model_key]
        prov = providers[entry.provider]
        if prov.auth_style == GCP_ADC:
            problem = gcp_credentials_problem()
            if problem:
                raise MissingProviderKey(
                    f"the matrix calls {model_key!r} (provider {entry.provider!r}) but "
                    f"{problem}"
                )
            if not prov.gcp_project:
                raise MissingProviderKey(
                    f"the matrix calls {model_key!r} (provider {entry.provider!r}) but "
                    f"{prov.gcp_project_env} (the Google Cloud project to bill) is not set"
                )
            states[entry.provider] = "Google application-default credentials found"
        elif prov.key_env is None:
            states[entry.provider] = "keyless (local upstream)"
        elif os.environ.get(prov.key_env):
            states[entry.provider] = f"{prov.key_env} exported"
        else:
            raise MissingProviderKey(
                f"{prov.key_env} is not exported, and the matrix calls {model_key!r} "
                f"(provider {entry.provider!r}). Export it before starting the run."
            )

    token = "aic-preflight"
    with tempfile.TemporaryDirectory() as tmp:
        proxy = KeyProxy(
            routes={k: Route(name=k, upstream=p.upstream, key=None,
                             auth_style=p.auth_style)
                    for k, p in providers.providers.items()},
            run_token=token,
            log_path=Path(tmp) / "preflight.jsonl",
        )
        port = proxy.start()
        try:
            route = next(iter(providers.providers))
            untokened = httpx.post(f"http://127.0.0.1:{port}/{route}/probe",
                                   json={}, timeout=10.0).status_code
            unknown = httpx.post(f"http://127.0.0.1:{port}/no-such-provider/probe",
                                 json={}, headers={"authorization": f"Bearer {token}"},
                                 timeout=10.0).status_code
        finally:
            proxy.stop()

    if (untokened, unknown) != (403, 404):
        raise BackendError(
            f"key proxy preflight failed: untokened request returned {untokened} "
            f"(expected 403) and an unknown route returned {unknown} (expected 404)"
        )

    return PreflightReport(
        backend="pi", agent_version=pi_version_line(), providers=states,
        proxy={"port": port, "untokened_status": untokened,
               "unknown_route_status": unknown},
    )


@dataclass
class MatrixResult:
    outcomes: list[CellOutcome] = field(default_factory=list)
    skipped: list[Cell] = field(default_factory=list)
    not_launched: list[Cell] = field(default_factory=list)
    total_usd: float = 0.0
    # What this invocation added to each paying account's ledger.
    usd_by_account: dict[str, float] = field(default_factory=dict)
    stopped_early: bool = False
    spend: dict[str, SpendReport] = field(default_factory=dict)


def apply_matrix_config(matrix: Matrix, cfg: RunConfig) -> RunConfig:
    """Layer a matrix's own design values onto `cfg`.

    The matrix wins over the config and the command line on purpose: the stopping rule is
    part of what a collection is, so the file that names the cells names it too, and no
    stray flag quietly collects a different study. Applying it twice is a no-op.
    """
    overrides: dict = {}
    for name in ("code_sessions", "code_handoff", "target_output_tokens",
                 "chat_target_output_tokens", "max_assistant_turns"):
        value = getattr(matrix, name)
        if value is not None:
            overrides[name] = value
    if not overrides:
        return cfg
    merged = cfg.model_copy(update=overrides)
    from ..config import DESIGN_FIELDS, paper_design
    design = paper_design()
    custom = any(getattr(merged, f) != design.get(f) for f in DESIGN_FIELDS)
    return merged.model_copy(update={"track": "custom" if custom else "paper"})


def cell_accounts(cell: Cell, registry: ModelRegistry, providers: ProviderRegistry,
                  human_sim_key: str) -> tuple[str | None, str | None]:
    """(subject's account, simulator's account) for one cell; None where free or absent."""
    subject = account_of(cell.model_key, registry, providers)
    sim = (account_of(human_sim_key, registry, providers)
           if cell.setting in SIMULATED_SETTINGS else None)
    return subject, sim


def split_by_account(cell: Cell, total: float, sim: float, registry: ModelRegistry,
                     providers: ProviderRegistry, human_sim_key: str) -> dict[str, float]:
    """A cell's cost, split over the accounts that pay it (the subject's and, in chat and
    code, the simulator's, which can differ)."""
    subject_acct, sim_acct = cell_accounts(cell, registry, providers, human_sim_key)
    parts: dict[str, float] = {}
    if subject_acct is not None:
        parts[subject_acct] = parts.get(subject_acct, 0.0) + max(total - sim, 0.0)
    if sim_acct is not None:
        parts[sim_acct] = parts.get(sim_acct, 0.0) + sim
    return parts


def run_matrix(
    matrix: Matrix,
    runs_root: Path | None = None,
    cfg: RunConfig | None = None,
    registry: ModelRegistry | None = None,
    max_total_usd: float | None = None,
    ledger_path: Path | None = None,
    limits_path: Path | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.time,
    chat_runner: Callable[..., RunMeta] | None = None,
    code_runner: Callable[..., RunMeta] | None = None,
    essay_runner: Callable[..., RunMeta] | None = None,
    require_sandbox_for_code: bool = True,
    preflight_checks: bool = True,
    human_sim_key: str = "human-sim",
    providers: ProviderRegistry | None = None,
    spend_ledger: SpendLedger | None = None,
) -> MatrixResult:
    """Execute every not-yet-done cell, in order, keeping the ledgers as it goes.

    Three ceilings apply: `cfg.max_usd_per_run` (inside each run), `max_total_usd` (this
    invocation; None means unbounded here, the caps still apply) and each account's
    cumulative spend cap. `preflight_checks` is off only for tests that inject their own
    runners. The spend check is never switched off: it is free to evaluate and it is the
    only guard on a key.
    """
    cfg = apply_matrix_config(matrix, cfg or load_run_config())
    registry = registry or load_model_registry()
    providers = providers or load_provider_registry()
    if human_sim_key not in registry:
        raise ValueError(f"unknown simulator model {human_sim_key!r}")
    from functools import partial

    from .chat import run_chat_session
    from .code import run_code_session
    chat_runner = chat_runner or partial(run_chat_session, human_sim_key=human_sim_key)
    code_runner = code_runner or partial(run_code_session, human_sim_key=human_sim_key)
    root = Path(runs_root) if runs_root is not None else Path("runs")
    ledger = Ledger(ledger_path or root / "ledger.csv")
    limit_log = Ledger(limits_path or root / "limit_incidents.csv", columns=LIMIT_COLUMNS)
    budget = float("inf") if max_total_usd is None else float(max_total_usd)

    result = MatrixResult()

    for cell in matrix.cells:
        if cell.setting not in registry[cell.model_key].settings:
            raise ValueError(f"{cell.model_key} is not collected in the {cell.setting} "
                             f"setting (registry `settings:`)")

    has_code = any(c.setting == "code" for c in matrix.cells)
    if has_code and require_sandbox_for_code:
        # Raises SandboxUnavailable: no code cell starts unless the sandbox has been
        # proved on this machine, for this agent and these policies.
        from ..backends.providers import pi_version
        fence = platform_fence()
        fence.require_sandbox(pi_version(), fence.profile_sha256(),
                              fence.proxy_policy_sha256(providers))
        os.environ["AIC_SANDBOXED"] = "1"

    pending = []
    for cell in matrix.cells:
        done, status = cell_is_done(
            cell, runs_root,
            required_sessions=cfg.code_sessions if cell.setting == "code" else 1,
        )
        if done:
            result.skipped.append(cell)
            print(f"skip  {cell.run_id}  (already {status})", flush=True)
        else:
            pending.append(cell)

    # What each pending cell is expected to cost, so a cell that would carry a total past
    # its ceiling is not launched. Checking only "total >= cap" would let the last cell
    # overshoot by its whole cost.
    projection_rows = project_cost(matrix, cfg, registry, human_sim_key=human_sim_key)
    projected = {c["run_id"]: c.get("usd_total", 0.0) for c in projection_rows}
    projected_sim = {c["run_id"]: c.get("usd_human_sim", 0.0) for c in projection_rows}

    def parts_of(cell: Cell, total: float, sim: float) -> dict[str, float]:
        return split_by_account(cell, total, sim, registry, providers, human_sim_key)

    # The spend check runs before preflight, so someone who has neither a cap nor a key is
    # told about the cap first: keys are meant to be exported only for bounded work.
    projections: dict[str, tuple[float, set[str]]] = {}
    for cell in pending:
        subject_acct, sim_acct = cell_accounts(cell, registry, providers, human_sim_key)
        for account, usd in parts_of(cell, projected.get(cell.run_id, 0.0),
                                     projected_sim.get(cell.run_id, 0.0)).items():
            prev, models = projections.get(account, (0.0, set()))
            models = set(models)
            if account == subject_acct:
                models.add(cell.model_key)
            if account == sim_acct:
                models.add(human_sim_key)
            projections[account] = (prev + usd, models)
    spend_ledger = spend_ledger or SpendLedger()
    result.spend = enforce_spend_caps(projections, cfg, spend_ledger)
    for report in result.spend.values():
        for line in report.lines():
            print(line, flush=True)

    if preflight_checks:
        report = preflight(matrix.cells, cfg, registry, providers=providers,
                           human_sim_key=human_sim_key)
        for line in report.lines():
            print(line, flush=True)

    for i, cell in enumerate(pending, 1):
        estimate = projected.get(cell.run_id, 0.0)

        # Two independent ceilings: `max_total_usd` bounds this invocation; the caps bound
        # each account's whole history, so they are re-checked before every cell.
        stop_reason_text = None
        if result.total_usd >= budget or result.total_usd + estimate > budget:
            stop_reason_text = (
                f"TOTAL LIMIT: {fmt_usd(result.total_usd)} + est. {fmt_usd(estimate)} "
                f"for {cell.run_id} would exceed --max-total-usd {fmt_usd(budget)}"
            )
        else:
            for account, est in parts_of(cell, estimate,
                                         projected_sim.get(cell.run_id, 0.0)).items():
                rep = result.spend[account]
                on_account = rep.already_billed_usd + result.usd_by_account.get(account, 0.0)
                if on_account + est > rep.cap_usd:
                    stop_reason_text = (
                        f"SPEND CAP: {account} stands at {fmt_usd(on_account)} and "
                        f"{cell.run_id} projects {fmt_usd(est)} more, past its "
                        f"{fmt_usd(rep.cap_usd)} cap"
                    )
                    break
        if stop_reason_text is not None:
            result.stopped_early = True
            result.not_launched.extend(pending[i - 1:])
            print(f"\n{stop_reason_text}; {len(result.not_launched)} cells not launched",
                  flush=True)
            break

        print(f"[{i}/{len(pending)}] {cell.run_id}  (cumulative {fmt_usd(result.total_usd)})",
              flush=True)
        outcome = run_cell(
            cell, cfg=cfg, registry=registry, runs_root=runs_root, track=cfg.track,
            limit_log=limit_log, sleep=sleep, now=now,
            chat_runner=chat_runner, code_runner=code_runner, essay_runner=essay_runner,
        )
        result.outcomes.append(outcome)
        result.total_usd += outcome.usd_estimate
        ledger.append(_ledger_row(outcome, cfg.track))
        # Completed or failed, the tokens were spent; the account ledger records both.
        for account, usd in parts_of(cell, outcome.usd_estimate,
                                     outcome.usd_human_sim).items():
            result.usd_by_account[account] = result.usd_by_account.get(account, 0.0) + usd
            spend_ledger.append(cell.run_id, cell.model_key, account, outcome.status,
                                usd, runs_root=root)
        print(
            f"    -> {outcome.status} / {outcome.stop_cause} · {outcome.turns} turns · "
            f"{outcome.output_tokens} tok · ${outcome.usd_estimate:.4f} · "
            f"{outcome.wall_secs:.0f}s",
            flush=True,
        )

    return result


def project_cost(
    matrix: Matrix,
    cfg: RunConfig,
    registry: ModelRegistry | None = None,
    turns_hint: int | None = None,
    human_sim_key: str = "human-sim",
) -> list[dict]:
    """A deliberately crude per-cell cost projection for `--dry-run`.

    Run cost is **superlinear in turns**: every turn resends the whole conversation, so
    input tokens grow roughly linearly with turn index and their sum grows with the square
    of it. A linear scale-up from a short pilot therefore understates a long run badly,
    which is a mistake worth guarding against — so the estimate
    sums a per-turn context-growth model instead of multiplying a per-run average.

    Every number here is a planning figure, not a measurement. The real ledger replaces it.
    """
    registry = registry or load_model_registry()
    from .. import pricing

    turns = turns_hint or cfg.max_assistant_turns

    rows = []
    for cell in matrix.cells:
        if cell.setting == "essay":
            # One call: the system prompt plus the assignment in, one essay out, no
            # simulator and no cache reuse (every essay is a fresh session).
            out = matrix.essay_output_tokens_estimate or ESSAY_OUTPUT_TOKENS_ESTIMATE
            subject_usd = pricing.usd(
                cell.model_key,
                {"input_tokens": ESSAY_INPUT_TOKENS_ESTIMATE, "output_tokens": out},
                registry=registry,
            )
            rows.append({
                "run_id": cell.run_id, "setting": "essay", "model_key": cell.model_key,
                "turns": 1, "usd_subject": round(subject_usd, 4),
                "usd_human_sim": 0.0, "usd_total": round(subject_usd, 4),
            })
            continue
        # Per setting, because the chat target can differ from the code one (the chat
        # setting raises it until the turn cap binds; see
        # RunConfig.chat_target_output_tokens).
        arm_target = cfg.target_output_tokens_for(cell.setting)
        # A code run is `code_sessions` repetitions of the per-session model,
        # each a fresh conversation over the same workspace. Later sessions open on a
        # slightly larger base (the modified tree plus MEMORY.md). Session-level
        # granularity because that is what the spend check bounds.
        sessions = cfg.code_sessions if cell.setting == "code" else 1
        per_turn_output = max(arm_target // max(turns, 1), 1)
        # Context at turn t ~= the seed prompt plus everything said so far.
        base_context = 2_000 if cell.setting == "chat" else 25_000
        # A code turn spends most of its tokens on tool traffic the transcript never
        # counts as output, so its context grows several times faster than a chat turn's.
        growth = per_turn_output * (1 if cell.setting == "chat" else 6)

        input_tokens = sum(
            (base_context + 2_000 * (s - 1)) + growth * t
            for s in range(1, sessions + 1)
            for t in range(turns)
        )
        usage = {
            # With caching, most of each turn's context is a cache read, not fresh input.
            "input_tokens": int(input_tokens * 0.15),
            "cache_read_input_tokens": int(input_tokens * 0.85),
            "cache_creation_input_tokens": (base_context + growth * turns) * sessions,
            "output_tokens": arm_target * sessions,
        }
        subject_usd = pricing.usd(cell.model_key, usage, registry=registry)
        # The simulator reads the same conversation but answers in ~100 tokens.
        sim_usd = pricing.usd(
            human_sim_key,
            {"input_tokens": int(input_tokens * 0.15),
             "cache_read_input_tokens": int(input_tokens * 0.85),
             "output_tokens": 100 * turns * sessions},
            registry=registry,
        )
        rows.append({
            "run_id": cell.run_id, "setting": cell.setting, "model_key": cell.model_key,
            "turns": turns, "usd_subject": round(subject_usd, 3),
            "usd_human_sim": round(sim_usd, 3), "usd_total": round(subject_usd + sim_usd, 3),
        })
    return rows
