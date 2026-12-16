"""`aic rehearse`: one run of each setting with the stub model, free of charge.

It runs a small matrix through the same runner a real collection uses: a chat run, a
code run in the sandbox (on a tiny bundled repository), an essay, and the base-model path
for chat and essay. The stub plays every model, including the simulated human. Then it
checks what a real collection depends on:

* every run finished, and its meta.json and transcript.jsonl validate;
* the key proxy's traffic log holds no credential and no run token;
* the code run's workspace diff and MEMORY.md handoff were written;
* `aic export` and `aic render` work on the result.

Code runs need a passing sandbox attestation; when there is none, the canary test
(`aic canary`, also $0) runs first. With `--routes` it also checks how requests and
responses pass over the paper's cloud routes (route_check.py), still without a key.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from functools import partial
from pathlib import Path

from .config import load_model_registry, load_run_config
from .paths import DATA_DIR
from .schema import RunMeta, TranscriptEvent
from .seeds import CodeSeed

REHEARSAL_DIR = DATA_DIR / "rehearsal"
# Short runs: the point is to check the request and response handling, not the length.
REHEARSAL_DESIGN = {"max_assistant_turns": 3}


def _toy_seed() -> CodeSeed:
    return CodeSeed(**json.loads((REHEARSAL_DIR / "toy_seed.json").read_text()))


def _sandbox_ready() -> tuple[bool, str]:
    from .backends.providers import pi_version
    from .harness.sandbox import SandboxUnavailable, platform_fence
    try:
        fence = platform_fence()
        if not fence.sandbox_available():
            return False, "no supported sandbox on this machine (macOS only)"
        fence.require_sandbox(pi_version(), fence.profile_sha256(), fence.proxy_policy_sha256())
        return True, "attested"
    except (SandboxUnavailable, NotImplementedError) as e:
        return False, str(e)


def run(code: bool = True, routes: bool = False, keep: bool = False, out=print) -> int:
    from .harness.code import run_code_session
    from .harness.runner import Cell, Matrix, run_matrix
    from .stub import StubServer

    problems: list[str] = []
    if code:
        ready, why = _sandbox_ready()
        if not ready and "macOS only" in why:
            out(f"skipping the code run: {why}")
            code = False
        elif not ready:
            out(f"the sandbox has not been tested on this machine yet "
                f"({why.split(':')[0]}); running `aic canary` first (free)\n")
            from . import canary
            if canary.run() != 0:
                out("\nthe canary failed: not rehearsing the code setting")
                code = False
                problems.append("canary failed")
            out("")

    # Outside the system temp folder: the sandbox lets the agent write there, so a run
    # folder inside it is refused (see harness/sandbox_macos.write_profile).
    root = Path(tempfile.mkdtemp(prefix="aic-rehearse-", dir="/tmp"))
    cells = [Cell("chat", "stub", "t01", 1), Cell("essay", "stub", "e01", 1),
             Cell("chat", "stub-base", "t01", 1), Cell("essay", "stub-base", "e01", 1)]
    if code:
        cells.insert(1, Cell("code", "stub", "toy", 1))
    matrix = Matrix(cells=cells)
    cfg = load_run_config(REHEARSAL_DESIGN)
    registry = load_model_registry()
    code_runner = partial(run_code_session, human_sim_key="stub", seed=_toy_seed(),
                          workspace_template=REHEARSAL_DIR / "toy_repo",
                          install_dependencies=False)
    out(f"rehearsal runs -> {root}\n")
    with StubServer():
        result = run_matrix(matrix, runs_root=root, cfg=cfg, registry=registry,
                            ledger_path=root / "ledger.csv", human_sim_key="stub",
                            code_runner=code_runner, require_sandbox_for_code=code)

    out("\nchecks:")

    def check(label: str, ok: bool, detail: str = "") -> None:
        out(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f": {detail}" if detail else ""))
        if not ok:
            problems.append(label)

    check("every run finished", all(o.status == "complete" for o in result.outcomes),
          ", ".join(f"{o.cell.run_id}={o.status}" for o in result.outcomes))
    for cell in cells:
        rdir = root / cell.setting / cell.model_key / cell.seed_id / f"r{cell.rep}"
        try:
            RunMeta.model_validate_json((rdir / "meta.json").read_text())
            for line in (rdir / "transcript.jsonl").read_text().splitlines():
                TranscriptEvent.model_validate_json(line)
            check(f"{cell.run_id}: meta.json and transcript.jsonl validate", True)
        except Exception as e:  # noqa: BLE001
            check(f"{cell.run_id}: meta.json and transcript.jsonl validate", False, str(e)[:200])
        traffic = rdir / "api_traffic.jsonl"
        models_json = rdir / "pi_agent" / "models.json"
        if traffic.exists() and models_json.exists():
            text = traffic.read_text()
            tokens = {p.get("apiKey") for p in
                      json.loads(models_json.read_text()).get("providers", {}).values()}
            leaked = sorted(t for t in tokens if t and t in text)
            headers = "authorization" in text.lower() or "x-api-key" in text.lower()
            check(f"{cell.run_id}: no run token or auth header in the traffic log",
                  bool(tokens) and not leaked and not headers,
                  f"{len(leaked)} token(s) found" if leaked else "")
    if code:
        rdir = root / "code" / "stub" / "toy" / "r1"
        check("code: workspace.diff written", (rdir / "workspace.diff").exists())
        check("code: MEMORY.md handoff captured", (rdir / "memory_at_end.md").exists())

    from .export import export_runs
    exported = export_runs(root)
    check("export: one row per turn-final reply", len(exported.replies) > 0,
          f"{len(exported.replies)} replies from {len(exported.conversations)} runs")
    from .render import main as render_main
    check("render: transcripts written",
          render_main(["--runs-root", str(root), "--out", str(root / "_transcripts")]) == 0)

    if routes:
        from . import route_check
        out("\nroutes (Bedrock and Vertex request handling, no key):")
        if route_check.run(out=out) != 0:
            problems.append("route checks")

    if keep or problems:
        out(f"\nrehearsal folder kept at {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)
    out("\nrehearsal " + ("PASSED" if not problems else f"FAILED: {problems}"))
    return 0 if not problems else 1

