"""`aic check-models`: send one "Say OK." to each model, through the real run path.

Each probe goes through exactly what a run uses: a scratch agent config, the key proxy,
Pi and the model's route. So a passing probe also shows that the key is found, that it
never reaches the traffic log, and that usage (reasoning tokens included) comes back.

A probe on a paid model is a real call on your key. It therefore goes through the same
spend check as a run and is added to the same spend ledger: a paid step outside the
ledger would make every later cap check read low.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from .backends.providers import MissingProviderKey, resolve_backend
from .config import ModelEntry, load_model_registry, load_provider_registry, load_run_config
from .harness.runner import SpendLedger, account_of, enforce_spend_cap
from .pricing import usd

SMOKE_PROMPT = "Say OK."
SMOKE_SYSTEM_PROMPT = "You are a helpful assistant."
# What one probe is assumed to cost before it runs, for the spend check. Deliberately an
# over-estimate: the check's job is to refuse early, and the measured figure replaces it.
PROBE_PROJECTION_USAGE = {"input_tokens": 200, "output_tokens": 100}


def probe(entry: ModelEntry, registry, providers) -> dict:
    """One "Say OK." through the full run path, in a scratch folder."""
    run_dir = Path(tempfile.mkdtemp(prefix=f"aic-probe-{entry.key}-"))
    try:
        spec = resolve_backend("pi", run_dir=run_dir, subject=entry, entries=(entry,),
                               registry=registry, providers=providers)
    except MissingProviderKey as e:
        shutil.rmtree(run_dir, ignore_errors=True)
        return {"is_error": True, "result": f"missing credential: {e}", "logged_exchanges": 0}
    except Exception as e:  # noqa: BLE001 - surfaced to the user
        shutil.rmtree(run_dir, ignore_errors=True)
        return {"is_error": True, "result": f"{type(e).__name__}: {e}", "logged_exchanges": 0}

    traffic = run_dir / "api_traffic.jsonl"

    def logged() -> str:
        return traffic.read_text() if traffic.exists() else ""

    try:
        factory = spec.session_factory(entry, "chat", "subject")
        session = factory(model_api_id=entry.api_id, system_prompt=SMOKE_SYSTEM_PROMPT,
                          cwd=run_dir / "cwd", tools="", timeout_s=180)
        completion = session.send(SMOKE_PROMPT)
        text = logged()
        prov = providers[entry.provider]
        leaks = []
        real_key = os.environ.get(prov.key_env) if prov.key_env else None
        if real_key and real_key in text:
            leaks.append(prov.key_env)
        token_source = spec.proxy.routes[entry.provider].token_source
        minted = getattr(token_source, "last_token", None)
        if minted and minted in text:
            leaks.append("google access token")
        if spec.run_token in text:
            leaks.append("run token")
        return {"is_error": False, "result": completion.text,
                "model_reported": completion.model_reported, "usage": completion.usage,
                "logged_exchanges": len(text.splitlines()), "credential_leaks": leaks}
    except Exception as e:  # noqa: BLE001
        # Read on the failure path too: a call that reached the vendor and then errored
        # may still have been billed.
        return {"is_error": True, "result": f"{type(e).__name__}: {e}",
                "logged_exchanges": len(logged().splitlines())}
    finally:
        spec.close()
        shutil.rmtree(run_dir, ignore_errors=True)


def run(keys: list[str] | None = None, cfg=None, out=print) -> int:
    registry = load_model_registry()
    providers = load_provider_registry()
    cfg = cfg or load_run_config()
    keys = keys or [k for k, e in registry.models.items() if e.role != "test"]
    unknown = [k for k in keys if k not in registry]
    if unknown:
        out(f"unknown model keys: {unknown}")
        return 2

    ledger = SpendLedger()
    projection = sum(usd(k, PROBE_PROJECTION_USAGE, registry=registry, cache_write_ttl="5m")
                     for k in keys)
    reports = enforce_spend_cap(keys, cfg, registry, projected_usd=projection,
                                providers=providers, spend_ledger=ledger)
    for report in reports.values():
        for line in report.lines():
            out(line)

    out(f"\nprobing {len(keys)} model(s) ...\n")
    results: dict[str, bool] = {}
    spent = 0.0
    for key in keys:
        entry = registry[key]
        result = probe(entry, registry, providers)
        usage = result.get("usage") or {}
        if result["is_error"]:
            ok, detail = False, str(result["result"])[:300]
        elif result.get("credential_leaks"):
            ok, detail = False, f"credential in the traffic log: {result['credential_leaks']}"
        elif not usage.get("output_tokens"):
            ok, detail = False, "no output-token usage reported"
        else:
            ok = True
            detail = (f"replied {str(result['result'])[:40]!r} · in/out/thinking "
                      f"{usage.get('input_tokens')}/{usage.get('output_tokens')}/"
                      f"{usage.get('thinking_tokens')}")
        results[key] = ok
        out(f"  {'ok  ' if ok else 'FAIL'}  {key:<20} {entry.api_id}: {detail}")
        account = account_of(key, registry, providers)
        # Recorded whether the probe passed or failed (a call that reached the vendor and
        # then errored still bills), but not when nothing left this machine.
        if account and result.get("logged_exchanges"):
            cost = usd(key, usage, registry=registry, cache_write_ttl="5m")
            ledger.append(f"probe-{key}", key, account, "complete" if ok else "failed",
                          cost, runs_root=None)
            spent += cost
    out(f"\n{sum(results.values())}/{len(results)} models answered"
        + (f" · probes cost about ${spent:.4f}" if spent else ""))
    return 0 if all(results.values()) else 1
