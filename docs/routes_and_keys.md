# Routes and keys

Every request goes through the **key proxy**, a small program the toolkit runs on your
computer. The agent (Pi) is given the proxy's local address and a password made up for
the run; the proxy checks the password, replaces it with your real API key and passes
the request on to the provider. Pi never holds a key, and `api_traffic.jsonl` (every
request and response) contains no keys.

Keys are environment variables you export in your shell. Nothing in this toolkit
writes, prints or stores them.

## The paper's route (`route: paper`, the default)

| Models | Provider | What you need |
|---|---|---|
| Claude (Sonnet 5, Opus 5, Opus 5.5, Fable 5, and the simulator Sonnet 4.6) | Amazon Bedrock, Converse API, `us-east-1` | `AWS_BEARER_TOKEN_BEDROCK` (a Bedrock API key) |
| GPT-5.6 Luna, Terra, Sol | Amazon Bedrock, OpenAI Responses API | the same key |
| GLM-5, Kimi K2.5 | Amazon Bedrock, OpenAI-compatible API | the same key |
| Gemini 4 Hydrogen, Neon, Argon, Carbon | Google Vertex AI, location `global` | `GOOGLE_CLOUD_PROJECT` (your project id) and `gcloud auth application-default login` |
| Llama 3.1 8B, OLMo 3 7B | your own server on `127.0.0.1:18000` | nothing; see [serve_small_model.md](../examples/serve_small_model.md) |

On Bedrock, enable access to each model in the AWS console first. The paper used
Bedrock's US model names (`us.` prefix), which route requests across US regions and
cost 1.1 times the maker's list price; the registry's prices include this. For Vertex
AI, the proxy gets short-lived access tokens from your Google login
(`gcloud auth application-default login`) and adds your project to each request. Your
project id is read from the variable, never written to any file.

Chat and code runs also use the simulated human (Claude Sonnet 4.6), so even a chat run
with a Gemini or local model needs the Bedrock key on the paper route. Essay runs do
not.

## Direct vendor APIs (`route: direct`)

Supported but **not tested** by the authors.

| Models | Provider | Variable |
|---|---|---|
| Claude | Anthropic API | `ANTHROPIC_API_KEY` |
| GPT-5.6 | OpenAI API (Responses) | `OPENAI_API_KEY` |
| Gemini 4 | Gemini API | `GEMINI_API_KEY` |
| GLM-5, Kimi K2.5 | OpenRouter | `OPENROUTER_API_KEY` |

Each model's `direct:` entry in `data/registry/models.yaml` gives its id and list price
on that route. What differs from the paper: prices without Bedrock's 1.1x, OpenRouter
may send GLM and Kimi requests to different hosting companies, and caching and thinking
settings follow each API. Run `aic check-models` before anything larger and compare a few transcripts with
the paper's route if you can.

You can also mix: keep `route: paper` and change one model with a `models:` entry in
`aic.yaml` (see [adding_models_and_seeds.md](adding_models_and_seeds.md)).

## Checking

- `aic doctor` lists which variables the configured matrix needs and which are set
  (it never prints a value).
- `aic rehearse --routes` checks how the toolkit builds requests and reads responses
  for every provider, against recorded example responses. Free; no network.
- `aic check-models` sends one short request per model, the same way a run does: a few
  cents in all. It needs a spend cap.

The simulated human's account is charged too: in the record of spending, a chat run's
cost is split between the model's account and the simulated human's.
