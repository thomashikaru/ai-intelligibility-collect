# aic.yaml

`aic init` writes a commented `aic.yaml` in the current folder. Commands read it from
the current folder, or from `--config FILE`. Every key is optional and every key is
checked: a typo is an error, not a silent default. Paths are relative to the file.

The file never holds a key. It names environment variables (`key_env`), and it is
refused if any value looks like a key or a field is named like one (`api_key`,
`token`, `secret`...).

| Key | Default | Meaning |
|---|---|---|
| `runs_root` | `runs` | where runs are written: `<runs_root>/<setting>/<model>/<seed>/r<rep>/` |
| `route` | `paper` | `paper` (Bedrock, Vertex AI, local) or `direct` (vendor APIs); see [routes_and_keys.md](routes_and_keys.md) |
| `human_sim` | `human-sim` | registry key of the simulated human (the paper: Claude Sonnet 4.6) |
| `matrix.models` | (required in `matrix`) | registry keys (`aic show models`) |
| `matrix.settings` | `[chat, code, essay]` | settings a model lacks are skipped (small models: no code) |
| `matrix.seeds` | the paper's | per setting, `all` or a list of seed ids |
| `matrix.reps` | the paper's | per setting, a list of repetition numbers |
| `spend.cap_usd` | none | spending limit per paying account, over everything ever recorded ([costs.md](costs.md)) |
| `spend.caps` | `{}` | limits for particular accounts, instead of `cap_usd`, e.g. `{OPENAI_API_KEY: 50}` |
| `spend.max_usd_per_run` | 40 | a run that reaches this ends as `budget_cap` and keeps its turns |
| `spend.max_total_usd` | none | stop launching runs once one `aic run` has spent this |
| `design` | the paper's | stopping rules (below); any change marks runs `track: custom` |
| `models` | `{}` | add or change models ([adding_models_and_seeds.md](adding_models_and_seeds.md)) |
| `providers` | `{}` | add or change model providers |
| `seeds` | `{}` | extra seed files: `{chat: x.json, code: y.json, essay: folder/}` |

The paper's seeds and repetitions: chat `t01`-`t10`, one repetition; code `c01`,
`c03`-`c06`, one repetition; essay `e01`-`e07`, ten repetitions each.

## design

The fields of `data/design.yaml` (`aic show design` prints it with comments):

| Field | Paper | Meaning |
|---|---|---|
| `max_assistant_turns` | 12 | chat and code: at most this many assistant turns |
| `chat_target_output_tokens` | 20000 | chat: stop once the subject has written this many output tokens |
| `target_output_tokens` | 8000 | code: stop once the turn-final replies reach about this many tokens |
| `code_target_counts` | `turn_final_prose_est` | code: what counts towards that target (an estimate from the replies' length) |
| `human_sim_max_tokens` | 500 | the simulator's maximum tokens per message |
| `assistant_max_tokens_chat` | 32000 | the subject's maximum output tokens per call |
| `code_sessions` | 1 | code: sessions per run, on the same working copy of the repository |
| `code_handoff` | `always` | code: end each session by asking the agent to write notes to MEMORY.md |
| `code_turn_timeout_s` | 14400 | code: time limit in seconds on one agent turn (a safety limit, not part of the design) |

Runs are collected one at a time, in the order of the matrix.

## Command-line overrides

`aic run` and `aic estimate` take `--matrix FILE` (a YAML file with a `matrix:`
section, to keep several matrices beside one `aic.yaml`) and `--runs-root DIR`.
`aic run` and `aic run-one` take `--spend-cap-usd` and `--max-usd-per-run`;
`aic run` also takes `--max-total-usd` and `--dry-run`.

## Where the toolkit keeps its own files

Two folders outside the repository, shown by `aic doctor`:

- **state**: `spend.csv` (the record of everything spent) and
  `sandbox_attestation.json` (the record of the last passed sandbox test);
- **cache**: the toolkit's copy of Pi and local copies of the code seeds' repositories.

Their location follows your operating system's conventions. Set `AIC_HOME` to put both
under one folder.
