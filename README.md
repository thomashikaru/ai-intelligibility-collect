# ai-intelligibility-collect

Collect chat conversations, coding sessions and essays from language models in the
same way as **"Why is AI-generated language so hard to understand?"** (Clark, Martin &
Mahowald, 2026, [arXiv:2610.29162](https://arxiv.org/abs/2610.29162)). The
companion toolkit [ai-intelligibility](https://github.com/thomashikaru/ai-intelligibility)
measures the linguistic features of what this one collects.

| Setting | What happens | Stops at |
|---|---|---|
| `chat` | A simulated human (Claude Sonnet 4.6, with a persona from the seed) chats with the model on a fixed topic | 12 assistant turns (or 20,000 output tokens) |
| `code` | The model works as a coding agent ([Pi](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) 0.84.4) on a small open-source repository, inside a sandbox, while a simulated developer reviews its work; the session ends with a request to write notes to `MEMORY.md` | 12 assistant turns, or about 8,000 tokens of replies |
| `essay` | The model gets a persuasive-essay assignment from the PERSUADE 2.0 corpus, verbatim, and writes one reply | one reply |

The paper's models: Claude Sonnet 5, Opus 5, Opus 5.5 and Fable 5; GPT-5.6 Luna, Terra
and Sol; GLM-5; Kimi K2.5; Gemini 4 Hydrogen, Neon, Argon and Carbon; and five small
open models (Llama 3.1 8B base and instruct, OLMo 3 7B base, instruct and think; chat
and essay only). Every prompt, persona, seed and stopping rule is listed verbatim in
[docs/study_design.md](docs/study_design.md); `aic show models|prompts|seeds|design`
prints them too.

### Key terms

- **Run**: one conversation, coding session or essay: one model, one seed, one
  repetition. A **matrix** is a set of runs (models x settings x seeds x repetitions).
- **Seed**: a fixed starting point: a chat topic with a persona and opening message
  (`t01`-`t10`), a repository at a pinned commit (`c01`-`c10`), or an essay assignment
  (`e01`-`e07`).
- **Turn-final reply**: the model's last message in a turn, the text a person would
  read. The paper's measures are computed on these.
- **Route**: how models are reached. `paper` is AWS Bedrock and Google Vertex AI, as in
  the paper; `direct` is each vendor's own API.
- **Track**: `paper` when the design is the paper's, `custom` when you changed it.
  Recorded in every run's `meta.json`.
- **Simulated human**: a second language model (Claude Sonnet 4.6) that plays the user
  in chat and code runs, following a persona.
- **Key proxy**: a small program on your computer that adds your API key to each request
  on its way out, so the coding agent never holds a key.
- **Stub model**: a scripted test model that runs on your computer and costs nothing,
  for checking that everything works before using real models.

## Platform support

- **Chat and essay**: macOS and Linux.
- **Code setting: macOS only.** The coding agent runs inside the macOS sandbox
  (Seatbelt), which stops it from writing outside its working folder, reaching the
  internet or reading your credentials. `aic canary` tests the sandbox on your machine
  before any code run. On Linux the code setting refuses to start.
  `src/ai_intelligibility_collect/harness/sandbox_linux.py` is a placeholder: it lists
  what a Linux sandbox must provide but does not implement it. You can point a coding
  agent at it and at [docs/sandbox.md](docs/sandbox.md) to write your own (for example
  with bubblewrap) and test it yourself, but this is **not officially supported**.

## Install

Needs Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), git, and (for chat and
code) Node.js 22.19 or newer.

```bash
git clone https://github.com/thomashikaru/ai-intelligibility-collect && cd ai-intelligibility-collect
uv sync
uv run aic install-agent     # the pinned Pi 0.84.4, into aic's own cache folder
uv run aic doctor
```

`install-agent` does not touch any `pi` you already have. Every command below is
`uv run aic ...`; with the virtual environment activated, plain `aic ...`.

## Try it without cost

```bash
uv run aic init          # writes aic.yaml in the current folder
uv run aic canary        # macOS: tests the code setting's sandbox (under a minute)
uv run aic rehearse      # chat, code and essay end to end with the stub model
```

`rehearse` collects one run of each setting with the stub model, through every part
of the toolkit (agent, key proxy, sandbox, simulated human, transcripts, export), and
checks the results. Add `--no-code` on Linux.

## Collecting

1. **Keys.** Export them in your shell; they never go in a file this toolkit reads
   ([docs/routes_and_keys.md](docs/routes_and_keys.md)). For the paper's route:
   `AWS_BEARER_TOKEN_BEDROCK`, and for Gemini `GOOGLE_CLOUD_PROJECT` plus
   `gcloud auth application-default login`.
2. **Choose what to collect** in `aic.yaml`: models, settings, seeds. The default
   is the paper's whole design for one cheap model (GPT-5.6 Luna).
3. **Set a spend cap** in `aic.yaml` (`spend: {cap_usd: ...}`). There is no default:
   paid commands refuse to start without one.
4. **Check and estimate**, then run:

```bash
uv run aic fetch-seeds        # code setting: downloads the 10 repositories (pinned, checked)
uv run aic estimate           # projected cost; sends nothing
uv run aic check-models       # one "Say OK." per model: cents, catches key problems early
uv run aic run                # resumable: run it again after any interruption
uv run aic status             # what is done, and what it cost
```

**A first paid run** costs well under a dollar:
`uv run aic run-one essay gpt-5-6-luna e01 --spend-cap-usd 1`.

What the paper's own runs cost is in [docs/costs.md](docs/costs.md): from $1.21 (GPT-5.6
Luna, all three settings) to $52 (Fable 5) per model, $291 in all. The code setting is
about 80% of it.

## Outputs

```
runs/<setting>/<model>/<seed>/r<rep>/
  meta.json           model, seed, status, why it stopped, tokens, USD estimate, versions, hashes
  transcript.jsonl    every event in order: messages, thinking, tool calls and results
  api_traffic.jsonl   every API request and response through the key proxy (no keys)
  workspace.diff      code: what the agent changed (and memory_at_end.md, its MEMORY.md)
```

```bash
uv run aic export runs -o replies.csv                     # one row per turn-final reply
uv run aic export runs -o chats.jsonl --format chat       # one conversation per line
uv run aic render runs/chat/gpt-5-6-luna/t01/r1           # a transcript as Markdown
```

`chats.jsonl` is the `chat_jsonl` input of
[ai-intelligibility](https://github.com/thomashikaru/ai-intelligibility). Every column
and field: [docs/data_format.md](docs/data_format.md).

## Documentation

| | |
|---|---|
| [study_design.md](docs/study_design.md) | every model, prompt, persona, seed and stopping rule, verbatim |
| [models.md](docs/models.md) | the models, how each is reached, and its settings |
| [routes_and_keys.md](docs/routes_and_keys.md) | Bedrock, Vertex AI, direct APIs, local models; which variables |
| [config.md](docs/config.md) | every key of `aic.yaml` |
| [costs.md](docs/costs.md) | the spend caps, `estimate`, and what the paper paid |
| [sandbox.md](docs/sandbox.md) | the code setting's sandbox, how it is tested, Linux |
| [data_format.md](docs/data_format.md) | run folders, `meta.json`, transcripts, exports |
| [reproducing.md](docs/reproducing.md) | collecting the paper's data again, and what will differ |
| [adding_models_and_seeds.md](docs/adding_models_and_seeds.md) | your own models, providers and seeds |
| [examples/serve_small_model.md](examples/serve_small_model.md) | serving the small open models locally |

Coding agents: see [AGENTS.md](AGENTS.md).

## Licences

Code: MIT ([LICENSE](LICENSE)). The essay assignments come from the PERSUADE 2.0 corpus
(Crossley et al., 2024) under CC BY-NC-SA 4.0
([LICENSE-PERSUADE.md](src/ai_intelligibility_collect/data/seeds/LICENSE-PERSUADE.md)).
The code seeds are downloaded from their own repositories under their own licences
(MIT, Apache-2.0 or BSD; listed in docs/study_design.md). Pi is MIT-licensed and
installed from npm.

## Citation

```bibtex
@article{clark2026intelligibility,
  title   = {Why is AI-generated language so hard to understand?},
  author  = {Clark, Thomas Hikaru and Martin, Matias B. and Mahowald, Kyle},
  journal = {arXiv preprint arXiv:2610.29162},
  year    = {2026}
}
```
