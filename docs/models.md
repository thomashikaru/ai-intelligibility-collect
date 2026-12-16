# The models

The toolkit's list of models (the registry) is `data/registry/models.yaml`;
`aic show models` prints it with prices, notes and the dates the prices were read.
[study_design.md](study_design.md) has a table of the models studied.

## The models studied

| Family | Models | Settings | Thinking |
|---|---|---|---|
| Claude | Sonnet 5, Opus 5, Opus 5.5, Fable 5 | chat, code, essay | on, at medium effort (Fable 5 always thinks) |
| GPT-5.6 | Luna, Terra, Sol | chat, code, essay | `reasoning.effort: medium` |
| GLM-5, Kimi K2.5 | | chat, code, essay | the provider's default |
| Gemini 4 | Hydrogen, Neon, Argon, Carbon | chat, code, essay | Google's default level for each model, sent explicitly: HIGH for Hydrogen and Neon, MEDIUM for Argon and Carbon |
| Small open models | Llama 3.1 8B base and instruct; OLMo 3 7B base, instruct, think | chat, essay | OLMo Think reasons before answering; the others do not |

All models get the same minimal system prompt with their own name and maker, at most
32,000 output tokens per call (Kimi's provider caps it at 16,384), and no sampling
settings from the toolkit: temperature and top-p are each API's defaults. The small
models use their repositories' own sampling settings. They are not trained to work as
coding agents, so they have no code runs. Base models have no chat
format: the conversation is written as a plain transcript for them to continue
([study_design.md](study_design.md#base-models)).

## Other models

- `human-sim`: Claude Sonnet 4.6, the simulated human for every model.
- `smoke`: Claude Haiku 4.5, the cheapest real model, for checking that a provider works.
- `stub`, `stub-base`: the toolkit's scripted test model, for free tests (`aic rehearse`, `aic canary`).

## Why these routes

The paper reached every commercial model except Gemini through one Amazon Bedrock
account, and Gemini through Vertex AI, so that one key and one bill covered the study.
The same models reached through their makers' own APIs should behave the same, but the
details of each request differ (thinking settings, caching, sometimes the servers that
run the model). This is why the `direct` route is supported but listed as untested
([routes_and_keys.md](routes_and_keys.md)).

## Model versions

A provider can update a model without changing its name. Every run's `meta.json`
records the model name sent, the name the provider reported back (`model_reported`)
and the date; compare these with the paper's when results differ. The small models are
fixed to one version of their weights on Hugging Face (`weights_revision`).
