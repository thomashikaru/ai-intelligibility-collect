"""`aic`: the command line.

    aic init                 write aic.yaml (the one file you edit)
    aic doctor               check this machine: Node, the agent, git, the sandbox, keys
    aic install-agent        install the pinned agent (Pi) into the cache folder
    aic show models|providers|prompts|design|seeds
                             print what the study uses, from the packaged files
    aic fetch-seeds          download the code setting's repositories (pinned, checked)
    aic canary               test the code setting's sandbox on this machine (free)
    aic rehearse             one run of each setting with the scripted test model (free)
    aic estimate             projected cost of the matrix in aic.yaml
    aic check-models         one "Say OK." per model, sent the way a run sends it (paid)
    aic run                  collect the matrix in aic.yaml (paid; resumable)
    aic run-one SETTING MODEL SEED
                             collect one run (paid)
    aic status               what is collected under the runs folder, and what it cost
    aic render [RUN_DIR...]  transcripts as Markdown, for reading
    aic export RUNS -o FILE  turn-final replies as a table (or conversations as JSONL)
    aic stub                 serve the scripted test model on this computer (for debugging)

Exit codes: 0 ok · 1 something failed · 2 bad input · 5 sandbox not tested ·
7 preflight failed (keys, agent version) · 8 spend cap refused.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .config import (
    DEFAULT_CONFIG_NAME,
    ConfigError,
    UserConfig,
    activate,
    load_user_config,
)
from .paths import DATA_DIR, PROMPTS_DIR, attestation_path, cache_dir, state_dir

EXAMPLE_CONFIG = DATA_DIR / "aic.example.yaml"


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


# --------------------------------------------------------------------------- config

def _load(args) -> UserConfig:
    """Read aic.yaml (or --config) and make it the active configuration."""
    path = Path(args.config) if getattr(args, "config", None) else None
    cfg = load_user_config(path)
    base = (path or Path(DEFAULT_CONFIG_NAME)).resolve().parent
    # Relative paths in aic.yaml are relative to the file, not to where aic is run.
    cfg = cfg.model_copy(update={
        "runs_root": str((base / cfg.runs_root).resolve()),
        "seeds": {k: str((base / v).resolve()) for k, v in cfg.seeds.items()},
    })
    activate(cfg)
    return cfg


def _runs_root(args, cfg: UserConfig) -> Path:
    return Path(args.runs_root).resolve() if getattr(args, "runs_root", None) else Path(cfg.runs_root)


# --------------------------------------------------------------------------- commands

def cmd_init(args) -> int:
    dest = Path(args.config or DEFAULT_CONFIG_NAME)
    if dest.exists() and not args.force:
        _err(f"{dest} exists; pass --force to overwrite it")
        return 2
    text = EXAMPLE_CONFIG.read_text()
    if args.route == "direct":
        text = text.replace("route: paper", "route: direct", 1)
    dest.write_text(text)
    print(f"wrote {dest}. Next: `aic doctor`, then `aic rehearse` (free).")
    return 0


def cmd_doctor(args) -> int:
    from .backends.agent import MIN_NODE, node_version, pi_executable, pinned_executable
    from .config import load_model_registry, load_provider_registry

    cfg = _load(args)
    ok = True

    def line(mark: str, label: str, detail: str = "") -> None:
        print(f"  {mark:<4} {label}" + (f": {detail}" if detail else ""))

    print(f"ai-intelligibility-collect {__version__} · Python {platform.python_version()} · "
          f"{platform.system()} {platform.machine()}")
    print(f"  state folder   {state_dir()}")
    print(f"  cache folder   {cache_dir()}")
    print(f"  runs folder    {cfg.runs_root}")
    print(f"  route          {cfg.route}\n")

    node = node_version()
    good_node = node is not None and node[:2] >= MIN_NODE
    ok &= good_node
    line("ok" if good_node else "FAIL", "Node.js",
         ".".join(map(str, node)) if node else f"not found (need >= {MIN_NODE[0]}.{MIN_NODE[1]})")

    providers = load_provider_registry()
    pin = providers.pi_version_pin
    exe = pi_executable(pin)
    try:
        version = subprocess.run([exe, "--version"], capture_output=True, text=True,
                                 check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        version = None
    good_pi = version == pin
    ok &= good_pi
    where = "pinned install" if Path(exe) == pinned_executable(pin) else exe
    line("ok" if good_pi else "FAIL", f"agent (Pi {pin})",
         f"{version} ({where})" if version else "not installed: run `aic install-agent`")

    line("ok" if shutil.which("git") else "FAIL", "git", shutil.which("git") or "not found")
    ok &= bool(shutil.which("git"))

    from .harness.sandbox import platform_fence
    try:
        fence = platform_fence()
        available = fence.sandbox_available()
    except Exception:  # noqa: BLE001
        available = False
    if not available:
        line("--", "sandbox (code setting)",
             "unsupported on this platform: chat and essay only (docs/sandbox.md)")
    else:
        from .backends.providers import pi_version
        try:
            fence.require_sandbox(pi_version(), fence.profile_sha256(),
                                  fence.proxy_policy_sha256())
            line("ok", "sandbox (code setting)", f"attested ({attestation_path()})")
        except Exception as e:  # noqa: BLE001
            line("--", "sandbox (code setting)", f"not tested yet: run `aic canary` (free). {e}"[:200])

    from .harness.workspace import mirror_path
    from .seeds import load_code_seeds
    seeds = load_code_seeds()
    have = sum(mirror_path(s).exists() for s in seeds)
    line("ok" if have == len(seeds) else "--", "code seeds",
         f"{have}/{len(seeds)} downloaded" + ("" if have == len(seeds) else
                                              ": run `aic fetch-seeds`"))

    # Credentials: names only, never values.
    registry = load_model_registry()
    needed: dict[str, list[str]] = {}
    keys = cfg.matrix.models + [cfg.human_sim] if cfg.matrix else list(registry.models)
    for key in keys:
        if key not in registry:
            ok = False
            line("FAIL", f"model {key!r}", "not in the registry (`aic show models`)")
            continue
        p = providers[registry[key].provider]
        if p.key_env:
            needed.setdefault(p.key_env, []).append(key)
        elif p.gcp_project_env:
            needed.setdefault(p.gcp_project_env, []).append(key)
    print()
    for env, models in sorted(needed.items()):
        present = bool(os.environ.get(env))
        line("ok" if present else "--", env,
             ("set" if present else "not set") + f" (needed by {', '.join(sorted(models)[:4])}"
             + ("…" if len(models) > 4 else "") + ")")
    if not cfg.spend.cap_usd and not cfg.spend.caps:
        line("--", "spend cap", "none set in aic.yaml: paid commands will refuse to start")
    print("\n" + ("ready" if ok else "not ready: fix the FAIL lines above"))
    return 0 if ok else 1


def cmd_install_agent(args) -> int:
    from .backends.agent import install_pi
    from .config import load_provider_registry
    providers = load_provider_registry()
    try:
        exe = install_pi(providers.pi_package, providers.pi_version_pin)
    except (RuntimeError, subprocess.CalledProcessError) as e:
        _err(f"install failed: {e}")
        return 1
    print(f"installed {providers.pi_package}@{providers.pi_version_pin} -> {exe}")
    return 0


def cmd_show(args) -> int:
    _load(args)
    from .config import load_model_registry, load_provider_registry
    what = args.what
    if what == "models":
        reg = load_model_registry()
        print(f"{'key':<20} {'role':<10} {'provider':<20} {'settings':<17} "
              f"{'$in/M':>7} {'$out/M':>7}  api_id")
        for k, m in reg.models.items():
            print(f"{k:<20} {m.role:<10} {m.provider:<20} {','.join(m.settings):<17} "
                  f"{m.input_per_mtok:>7.2f} {m.output_per_mtok:>7.2f}  {m.api_id}")
    elif what == "providers":
        prov = load_provider_registry()
        for k, p in prov.providers.items():
            cred = p.key_env or (f"gcp ({p.gcp_project_env})" if p.gcp_project_env else "none")
            flag = "  [untested]" if p.untested else ""
            print(f"{k:<22} {p.api:<24} {cred:<26} {p.upstream}{flag}")
    elif what == "prompts":
        for f in sorted(PROMPTS_DIR.glob("*.txt")):
            print(f"===== {f.stem} =====\n{f.read_text().rstrip()}\n")
    elif what == "design":
        print((DATA_DIR / "design.yaml").read_text())
    elif what == "seeds":
        from .seeds import load_chat_seeds, load_code_seeds, load_essay_seeds
        for sid, s in load_chat_seeds().items():
            print(f"chat  {sid}  {s.topic}")
        for sid, s in load_code_seeds().items():
            print(f"code  {sid}  {s.name} @ {s.sha[:10]} ({s.language}; {s.test_cmd})")
        for sid, s in load_essay_seeds().items():
            print(f"essay {sid}  {s.prompt_name}")
    return 0


def cmd_fetch_seeds(args) -> int:
    _load(args)
    from .seed_fetch import fetch
    return fetch(args.seed_ids or None, refresh=args.refresh)


def cmd_canary(args) -> int:
    _load(args)
    from . import canary
    from .harness.sandbox import SandboxUnavailable
    try:
        return canary.run(model=args.model, only=args.only, write=not args.no_write)
    except SandboxUnavailable as e:
        _err(str(e))
        return 5


def cmd_rehearse(args) -> int:
    _load(args)
    from . import rehearse
    return rehearse.run(code=not args.no_code, routes=args.routes, keep=args.keep)


def _matrix_from(args, cfg: UserConfig):
    from .harness.runner import Matrix, expand_matrix, load_matrix
    if getattr(args, "matrix", None):
        return load_matrix(Path(args.matrix))
    if cfg.matrix is None:
        raise ConfigError("aic.yaml has no `matrix:` (which models, settings, seeds); "
                          "see `aic init`")
    m = cfg.matrix
    cells = expand_matrix(m.models, list(m.settings), seeds=dict(m.seeds), reps=dict(m.reps))
    return Matrix(cells=cells, max_total_usd=cfg.spend.max_total_usd)


def _run_config(args, cfg: UserConfig):
    return cfg.run_config(spend_cap_usd=getattr(args, "spend_cap_usd", None),
                          max_usd_per_run=getattr(args, "max_usd_per_run", None))


def cmd_estimate(args) -> int:
    import yaml

    from .harness.runner import apply_matrix_config, cell_is_done, fmt_usd, project_cost
    cfg = _load(args)
    matrix = _matrix_from(args, cfg)
    run_cfg = apply_matrix_config(matrix, _run_config(args, cfg))
    rows = project_cost(matrix, run_cfg, human_sim_key=cfg.human_sim)
    measured = yaml.safe_load((DATA_DIR / "paper_costs.yaml").read_text())["measured"]
    root = _runs_root(args, cfg)

    by_model: dict[tuple[str, str], list] = {}
    pending_total = 0.0
    for row, cell in zip(rows, matrix.cells, strict=True):
        done, _ = cell_is_done(cell, root)
        agg = by_model.setdefault((cell.model_key, cell.setting), [0, 0, 0.0])
        agg[0] += 1
        agg[1] += 0 if done else 1
        if not done:
            agg[2] += row["usd_total"]
            pending_total += row["usd_total"]
    paper_counts = {"chat": 10, "code": 5, "essay": 70}
    print(f"{'model':<20} {'setting':<6} {'runs':>5} {'to do':>6} {'projected':>10} "
          f"{'paper measured':>15}")
    for (model, setting), (n, todo, usd) in by_model.items():
        m = measured.get(model, {}).get(f"{setting}_usd")
        ref = "" if m is None else f"${m / paper_counts[setting] * n:,.2f}"
        print(f"{model:<20} {setting:<6} {n:>5} {todo:>6} {fmt_usd(usd):>10} {ref:>15}")
    print(f"\nprojected for the runs still to do: ~{fmt_usd(pending_total)}")
    print("Projections are rough planning figures (they model context growing turn by turn)."
          "\n'paper measured' scales what the paper's own runs of that model cost to this "
          "many runs;\nit applies only under the paper's design and route. docs/costs.md "
          "has the details.")
    return 0


def _report_run_errors(e: Exception) -> int:
    from .backends.base import BackendError
    from .harness.runner import SpendCapRequired
    from .harness.sandbox import SandboxUnavailable
    if isinstance(e, SpendCapRequired):
        _err(f"\nSPEND CAP: nothing was launched.\n  {e}")
        return 8
    if isinstance(e, SandboxUnavailable):
        _err(f"\nSANDBOX NOT PROVED: refusing to run code cells.\n  {e}")
        return 5
    if isinstance(e, BackendError):
        _err(f"\nPREFLIGHT FAILED: nothing was launched.\n  {e}")
        return 7
    raise e


def _summarize(result) -> int:
    from .harness.runner import TERMINAL_STATUSES, fmt_usd
    failed = [o for o in result.outcomes if o.status not in TERMINAL_STATUSES]
    counts: dict[str, int] = {}
    for o in result.outcomes:
        counts[o.status] = counts.get(o.status, 0) + 1
    detail = ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "none run"
    print(f"\n{len(result.outcomes) - len(failed)} finished ({detail}) · {len(failed)} failed · "
          f"{len(result.skipped)} already done · {len(result.not_launched)} not launched · "
          f"{fmt_usd(result.total_usd)} this time")
    for account, usd in sorted(result.usd_by_account.items()):
        rep = result.spend.get(account)
        if rep is not None:
            print(f"  {account}: {fmt_usd(rep.already_billed_usd + usd)} of "
                  f"{fmt_usd(rep.cap_usd)} cap used")
    for o in failed:
        print(f"  FAILED {o.cell.run_id}: {o.status}: {(o.error or '')[:160]}")
    return 1 if (failed or result.stopped_early) else 0


def cmd_run(args) -> int:
    from .harness.runner import apply_matrix_config, fmt_usd, run_matrix
    cfg = _load(args)
    matrix = _matrix_from(args, cfg)
    run_cfg = apply_matrix_config(matrix, _run_config(args, cfg))
    root = _runs_root(args, cfg)
    budget = args.max_total_usd if args.max_total_usd is not None else matrix.max_total_usd
    print(f"{len(matrix.cells)} runs · design: {run_cfg.track} · route: {cfg.route} · "
          f"runs folder: {root}")
    print(f"this invocation's ceiling: {fmt_usd(budget) if budget is not None else 'none'}\n")
    if args.dry_run:
        return cmd_estimate(args)
    try:
        result = run_matrix(matrix, runs_root=root, cfg=run_cfg, max_total_usd=budget,
                            human_sim_key=cfg.human_sim)
    except Exception as e:  # noqa: BLE001 - mapped to exit codes
        return _report_run_errors(e)
    return _summarize(result)


def cmd_run_one(args) -> int:
    from .harness.runner import Cell, Matrix, run_matrix
    cfg = _load(args)
    matrix = Matrix(cells=[Cell(args.setting, args.model, args.seed, args.rep)])
    try:
        result = run_matrix(matrix, runs_root=_runs_root(args, cfg),
                            cfg=_run_config(args, cfg), human_sim_key=cfg.human_sim)
    except Exception as e:  # noqa: BLE001
        return _report_run_errors(e)
    return _summarize(result)


def cmd_status(args) -> int:
    from .harness.runner import SpendLedger, fmt_usd
    cfg = _load(args)
    root = _runs_root(args, cfg)
    counts: dict[tuple[str, str], dict[str, int]] = {}
    usd: dict[tuple[str, str], float] = {}
    for meta_path in sorted(root.glob("*/*/*/r*/meta.json")):
        if "." in meta_path.parent.name:
            continue  # a retired attempt
        meta = json.loads(meta_path.read_text())
        k = (meta["setting"], meta["model_key"])
        counts.setdefault(k, {})[meta["status"]] = counts.get(k, {}).get(meta["status"], 0) + 1
        usd[k] = usd.get(k, 0.0) + float(meta.get("usd_estimate") or 0.0)
    if not counts:
        print(f"no runs under {root}")
    for (setting, model), c in sorted(counts.items()):
        detail = ", ".join(f"{n} {s}" for s, n in sorted(c.items()))
        print(f"  {setting:<6} {model:<20} {detail:<36} {fmt_usd(usd[(setting, model)])}")
    ledger = SpendLedger()
    if ledger.path.exists():
        print(f"\nspend ledger ({ledger.path}): {fmt_usd(ledger.total_usd())} on record")
    return 0


def cmd_render(args) -> int:
    from .render import main as render_main
    return render_main(args.rest)


def cmd_export(args) -> int:
    from .export import export_runs, write_export
    result = export_runs(Path(args.runs_root), strip_leaks=args.strip_leaked_reasoning)
    out = write_export(result, Path(args.out), fmt=args.format)
    n = len(result.conversations) if args.format == "chat" else len(result.replies)
    print(f"wrote {n} {'conversations' if args.format == 'chat' else 'replies'} from "
          f"{len(result.conversations)} runs -> {out}")
    if result.skipped:
        print(f"skipped {len(result.skipped)} run(s): "
              + ", ".join(f"{s['run_id']} ({s['reason']})" for s in result.skipped[:10]))
    for issue in result.issues[:20]:
        print(f"  note: {issue}")
    return 0


def cmd_check_models(args) -> int:
    from . import check_models
    cfg = _load(args)
    try:
        return check_models.run(args.models or None, cfg=_run_config(args, cfg))
    except Exception as e:  # noqa: BLE001
        return _report_run_errors(e)


def cmd_stub(args) -> int:
    from .stub import serve_forever
    serve_forever(args.port)
    return 0


# --------------------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aic", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, func, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.add_argument("--config", metavar="FILE",
                        help=f"configuration file (default: ./{DEFAULT_CONFIG_NAME})")
        sp.set_defaults(func=func)
        return sp

    sp = add("init", cmd_init, "write aic.yaml, the one file you edit")
    sp.add_argument("--route", choices=["paper", "direct"], default="paper",
                    help="paper: AWS Bedrock + Google Vertex AI, as in the paper; direct: "
                         "each vendor's own API (untested by the authors)")
    sp.add_argument("--force", action="store_true")

    add("doctor", cmd_doctor, "check Node, the agent, git, the sandbox, seeds and keys")
    add("install-agent", cmd_install_agent, "install the pinned agent (Pi) into the cache folder")

    sp = add("show", cmd_show, "print the models, providers, prompts, design or seeds")
    sp.add_argument("what", choices=["models", "providers", "prompts", "design", "seeds"])

    sp = add("fetch-seeds", cmd_fetch_seeds, "download the code setting's repositories")
    sp.add_argument("seed_ids", nargs="*", help="only these seeds (default: all)")
    sp.add_argument("--refresh", action="store_true", help="download again")

    sp = add("canary", cmd_canary, "test the code setting's sandbox on this machine (free)")
    sp.add_argument("--model", default="stub",
                    help="model that drives the agent (default: the scripted test model, free)")
    sp.add_argument("--only", help="run one check by name (no attestation written)")
    sp.add_argument("--no-write", action="store_true", help="do not write the attestation")

    sp = add("rehearse", cmd_rehearse, "one run of each setting with the scripted test model (free)")
    sp.add_argument("--no-code", action="store_true", help="skip the code setting")
    sp.add_argument("--routes", action="store_true",
                    help="also check requests over the Bedrock and Vertex routes (no key)")
    sp.add_argument("--keep", action="store_true", help="keep the rehearsal's runs")

    for name, func, help_ in (
        ("estimate", cmd_estimate, "projected cost of the matrix"),
        ("run", cmd_run, "collect the matrix in aic.yaml (paid; resumable)"),
    ):
        sp = add(name, func, help_)
        sp.add_argument("--matrix", metavar="FILE",
                        help="a matrix file instead of aic.yaml's `matrix:`")
        sp.add_argument("--runs-root", metavar="DIR", help="override aic.yaml's runs_root")
        if name == "run":
            sp.add_argument("--dry-run", action="store_true", help="estimate only")
            sp.add_argument("--max-total-usd", type=float, metavar="USD",
                            help="stop launching runs once this invocation has spent this")
            sp.add_argument("--spend-cap-usd", type=float, metavar="USD",
                            help="cumulative cap per paying account (overrides aic.yaml)")
            sp.add_argument("--max-usd-per-run", type=float, metavar="USD")

    sp = add("run-one", cmd_run_one, "collect one run (paid)")
    sp.add_argument("setting", choices=["chat", "code", "essay"])
    sp.add_argument("model")
    sp.add_argument("seed")
    sp.add_argument("--rep", type=int, default=1)
    sp.add_argument("--runs-root", metavar="DIR")
    sp.add_argument("--spend-cap-usd", type=float, metavar="USD")
    sp.add_argument("--max-usd-per-run", type=float, metavar="USD")

    sp = add("check-models", cmd_check_models, "one 'Say OK.' per model, through the real path (paid)")
    sp.add_argument("models", nargs="*", help="registry keys (default: every model)")
    sp.add_argument("--spend-cap-usd", type=float, metavar="USD")

    sp = add("status", cmd_status, "what is collected, and what it cost")
    sp.add_argument("--runs-root", metavar="DIR")

    sp = sub.add_parser("render", help="transcripts as Markdown (aic render --help)",
                        add_help=False)
    sp.add_argument("rest", nargs=argparse.REMAINDER)
    sp.set_defaults(func=cmd_render)

    sp = add("export", cmd_export, "turn-final replies as a table, or conversations as JSONL")
    sp.add_argument("runs_root", metavar="RUNS")
    sp.add_argument("-o", "--out", required=True,
                    help="output file: .jsonl, .csv or .parquet (parquet needs pandas)")
    sp.add_argument("--format", choices=["replies", "chat"], default="replies")
    sp.add_argument("--strip-leaked-reasoning", action="store_true",
                    help="cut a leading 'Thinking Process:' block some models write into "
                         "the reply (the paper's exports did)")

    sp = add("stub", cmd_stub, "serve the scripted test model on this computer")
    from .stub import DEFAULT_PORT
    sp.add_argument("--port", type=int, default=DEFAULT_PORT)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as e:
        _err(f"configuration error: {e}")
        return 2
    except KeyboardInterrupt:
        _err("\ninterrupted: re-run the same command to resume")
        return 130


if __name__ == "__main__":
    sys.exit(main())
