# Guide for coding agents

You were probably asked to "collect conversations from model X the way the paper did",
"add my own model" or "add my own topics". This file says how, and what not to break.

## Rules that protect the user

- **Never send a paid request without the user's approval of the amount.** Run
  `aic estimate` (free) and report its numbers first. `run`, `run-one` and
  `check-models` are paid; `rehearse`, `canary`, `estimate`, `doctor`, `show`,
  `status`, `render` and `export` are free.
- **Never raise a spend cap on your own.** A refusal with exit code 8 is the cap doing
  its job; report it and ask.
- **Never put a key in a file or on a command line.** Keys are environment variables
  that the user exports; `aic.yaml` names variables (`key_env`), and the config loader
  refuses anything shaped like a key. Do not print or read the user's key files.
- **Do not weaken the sandbox** (`harness/sandbox_macos.py`) to make a code run start.
  Exit code 5 means the sandbox has not been tested on this machine: run `aic canary`.

## The recipe

1. `uv sync`, `uv run aic install-agent`, `uv run aic doctor`. Fix what doctor marks
   (`--`) if the user's goal needs it.
2. `uv run aic init`, then `uv run aic rehearse` (add `--no-code` on Linux). It runs
   the stub model at $0 and must end with `rehearsal PASSED`. `uv run pytest` must pass.
3. Edit `aic.yaml` for what the user wants (reference: `docs/config.md`). Use
   `aic show models` and `aic show seeds` for the keys.
4. `uv run aic estimate`; tell the user the projected cost and the paper's measured
   cost beside it. Set `spend.cap_usd` only to a value the user gave.
5. With approval: `uv run aic check-models` (cents), then `uv run aic run`. It is
   resumable; after any failure, fix the cause and run it again. Finished runs are
   skipped.
6. `uv run aic status`, then `uv run aic export runs -o replies.csv` (or
   `--format chat` for the `ai-intelligibility` toolkit).

## Invariants: do not change these if data is to be compared with the paper

- The prompt files in `src/ai_intelligibility_collect/data/prompts/`, the seeds in
  `data/seeds/`, and the design in `data/design.yaml`. `tests/test_prompt_parity.py`
  checks every prompt against the hashes of what the paper sent. To vary the design,
  use `aic.yaml`'s `design:` section: the runs are then marked `track: custom`.
- The agent version (Pi 0.84.4, `data/registry/providers.yaml`). Another version is a
  different condition, and the sandbox attestation is tied to the version.
- How turn-final replies are chosen (`harness/transcript.py`, `export.py`).
- `docs/study_design.md` is generated: after changing a prompt or seed in a custom fork,
  regenerate it with `python -m ai_intelligibility_collect.study_design > docs/study_design.md`.

## Common tasks

**Add a model** (`docs/adding_models_and_seeds.md`): a `models:` entry in `aic.yaml`
(`api_id`, `provider`, prices), plus a `providers:` entry if it needs a new endpoint
(`api`: `openai-completions`, `openai-responses`, `anthropic-messages`,
`google-generative-ai`; `upstream`; `key_env`; `vendor_name` and `assistant_name`,
which fill the identity prompt). Then `aic check-models <key>` with the user's approval.

**Add seeds**: JSON files of the same shape as the packaged ones, named in `aic.yaml`
under `seeds:`. New code seeds need `aic fetch-seeds`.

**Linux code setting**: not supported. `harness/sandbox_linux.py` is a placeholder
that lists the functions a Linux sandbox must provide; implementing it is the user's
project, and it must pass `aic canary`
(`canary.py`) before any code run. Read `docs/sandbox.md` first.

## Where things are

| Path | What |
|---|---|
| `cli.py` | every command |
| `config.py` | `aic.yaml`, the model and provider registries, the design |
| `data/` | prompts, seeds, registry, design, the paper's measured costs |
| `harness/chat.py`, `code.py`, `essay.py` | one run of each setting |
| `harness/human_sim.py` | the simulated human |
| `harness/runner.py` | the matrix, retries, ledgers, spend caps |
| `harness/sandbox_macos.py`, `canary.py` | the code setting's sandbox and its test |
| `backends/` | Pi, the key proxy, providers, text completion for base models |
| `stub.py`, `rehearse.py`, `route_check.py` | the $0 stub model and the checks built on it |
| `export.py`, `render.py` | outputs |

Exit codes: 0 ok, 1 failed, 2 bad input or config, 5 sandbox not proved, 7 preflight
failed (keys, agent version), 8 spend cap refused.
