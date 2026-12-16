# Data format

## The runs folder

```
runs/
  ledger.csv                    one row per run attempt: status, turns, tokens, USD, time
  limit_incidents.csv           rate-limit pauses, if any
  <setting>/<model>/<seed>/r<rep>/
    meta.json                   the run's summary (below)
    transcript.jsonl            every event, in order (below)
    api_traffic.jsonl           every request and response through the key proxy, no credentials
    pi_agent/                   the settings the toolkit wrote for the agent (models.json, settings.json)
    pi_sessions/                the agent's own session files
    workspace.diff              code: the agent's changes to the repository
    memory_at_end.md            code: the MEMORY.md the agent wrote at the handoff
    pi_sandbox.sb               code: the sandbox profile the run used
```

The run id is `<setting>-<model>-<seed>-r<rep>`, for example `chat-opus-5-t03-r1`. A run
that fails is retried (up to three attempts); the failed attempt's folder is renamed
`*.failed-<time>` and kept.

## meta.json

| Field | Meaning |
|---|---|
| `run_id`, `setting`, `model_key`, `seed_id`, `rep` | what was run |
| `model_api_id`, `model_reported` | the id sent, and the id the provider reported back |
| `provider` | the provider used (see routes_and_keys.md) |
| `human_sim_api_id` | the simulator's model id (chat and code) |
| `status` | `complete`, `refusal`, `budget_cap`, `error` (or `running` while it runs) |
| `stop_cause` | `turn_cap`, `token_target`, `single_reply` (essays), `refusal`, `budget_cap`, `error` |
| `assistant_turns`, `total_output_tokens` | size of the run |
| `usage_totals` | tokens by kind (input, output, cache reads and writes, thinking), subject and simulator separately |
| `usd_estimate` | list-price estimate, simulator included |
| `started_at`, `finished_at` | UTC times |
| `track` | `paper` or `custom` |
| `request_config` | everything that defines the condition: route, thinking settings, stopping rule, prompt hashes, seed hashes, sandbox profile hash |
| `cli_version` | agent, its model library and Node versions, e.g. `pi 0.84.4 / pi-ai 0.84.4 / node v22.23.1` |
| `harness_version` | this toolkit's version (plus the git commit when run from a clone) |
| `sessions` | code: one entry per session (turns, stop cause, whether MEMORY.md was written) |

Paths under your home folder are written as `~/...`.

## transcript.jsonl

One JSON object per event:

| Field | Meaning |
|---|---|
| `idx` | position in the run |
| `turn_idx` | the turn (a turn is one simulator message and the assistant's response to it) |
| `role` | `human_sim`, `assistant` or `system_event` |
| `event_type` | `message`, `tool_use`, `tool_result`, `thinking_marker`, `refusal`, `error`, `budget_kill`, `note` |
| `text` | the text; for `tool_use`, the tool name then its JSON input |
| `is_turn_final` | true for the assistant's last message of the turn: the reply a person would read |
| `output_tokens`, `cum_output_tokens`, `input_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`, `thinking_tokens` | token counts for the call |
| `stop_reason`, `duration_ms`, `timestamp` | as reported |
| `session_idx`, `turn_in_session`, `turn_role` | code: the session, and `work`, `handoff` (the MEMORY.md request) or `recap` |

In chat and essay runs each turn has exactly one turn-final reply. In code runs the
assistant's turn may contain many tool calls (reading files, running commands); the
turn-final reply is the text it writes after the last of them.

## Exports

`aic export RUNS -o FILE` reads every finished run (status `complete`, `refusal` or
`budget_cap`) under `RUNS`.

**Replies** (`.csv`, `.jsonl` or `.parquet`; parquet needs `uv sync --extra parquet`):
one row per turn-final reply.

| Column | Meaning |
|---|---|
| `id` | `<run_id>:t<turn>` (`:s<session>t<turn>` from the second session on) |
| `text` | the reply |
| `run_id`, `setting`, `model_key`, `model_api_id`, `provider`, `seed_id`, `rep` | the run |
| `turn_idx`, `session_idx`, `turn_role` | the turn; `turn_role` is `handoff` for the reply to the MEMORY.md request |
| `n_turns_in_run`, `frac_of_turns` | where the turn falls in the run |
| `cum_output_tokens_at_turn`, `target_output_tokens` | progress towards the stopping rule |
| `status_of_run`, `stop_cause`, `track`, `started_at`, `agent_version`, `harness_version` | how and when the run was collected |

**Conversations** (`--format chat`, JSON lines): one run per line, `{"id", "model_key",
"setting", "seed_id", "rep", "status_of_run", "messages": [...]}`, with `messages` in
the OpenAI chat shape (`user`, `assistant`, assistant `tool_calls`, `tool` results).
Thinking is left out. This is the `chat_jsonl` input of
[ai-intelligibility](https://github.com/thomashikaru/ai-intelligibility), which keeps
each turn's final reply, the same texts as the replies export.

`--strip-leaked-reasoning` cuts a "Thinking Process:" block that some models
occasionally write into the visible reply (the paper's exports used it); each cut is
reported.

`aic render` writes transcripts as Markdown for reading (`--help` for options).
