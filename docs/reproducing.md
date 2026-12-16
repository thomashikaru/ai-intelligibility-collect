# Reproducing the paper's collection

## The paper's matrix

| Setting | Seeds | Repetitions | Runs per model |
|---|---|---|---|
| chat | t01-t10 | 1 | 10 |
| code | c01, c03, c04, c05, c06 | 1 | 5 |
| essay | e01-e07 | 10 | 70 |

for each of the 13 hosted models in all three settings, and the 5 small open models in
chat and essay. These are the defaults: a `matrix:` that names only models collects
exactly this.

```yaml
# aic.yaml
route: paper
matrix:
  models: [sonnet-5, opus-5, opus-5-5, fable-5, gpt-5-6-luna, gpt-5-6-terra,
           gpt-5-6-sol, glm-5, kimi-k2-5, gemini-4-hydrogen, gemini-4-neon,
           gemini-4-argon, gemini-4-carbon]
spend:
  caps: {AWS_BEARER_TOKEN_BEDROCK: 300, "gcp:GOOGLE_CLOUD_PROJECT": 120}
```

```bash
uv run aic doctor && uv run aic canary && uv run aic fetch-seeds
uv run aic estimate
uv run aic check-models
uv run aic run            # resumable; the code setting takes the longest
```

The paper spent about 291 USD on this ([costs.md](costs.md)); the caps above leave
room for the estimates' margin. Collect the small models separately, one at a time,
with the server running ([serve_small_model.md](../examples/serve_small_model.md)).

Runs are independent, so you can start with a few models and add more later; finished
runs are skipped.

## What stays the same

- Every prompt, persona and seed, byte for byte (`tests/test_prompt_parity.py` checks
  them against the hashes of what the paper sent).
- The stopping rules (`data/design.yaml`), the agent (Pi 0.84.4) and its configuration,
  the sandbox profile, the model ids and the thinking settings.
- The code seeds' repositories, fixed to one commit and checked against a hash of their files.

## What will differ

- **Sampling.** Every run is one sample from the model; your conversations will not
  match the paper's word for word. The paper's comparisons are between models, over many
  replies.
- **The models themselves.** Hosted models can be updated behind the same id, or
  retired. Compare `model_reported` and the date in `meta.json` with the paper's.
- **Node.js.** The paper ran Pi on Node v22.23.1. Node is not pinned here (Pi needs
  22.19 or newer); `meta.json` records the version used.
- **Prices.** The registry's prices were read between September and November 2026;
  the estimates and caps use them.
- **Small models.** The paper served 8-bit MLX weights on a Mac; other precisions or
  servers give somewhat different text.
- **Working copy setup.** Two small details of how the repository copy is prepared
  differ from the paper's code: the name git records as the author of the starting
  commit, and the list of files git is told to ignore. The model is unlikely to notice
  either. The folder path, which appears in the agent's prompt, is unchanged
  (`/tmp/aid-workspaces/`).

## Checking your collection

- `aic status`: what is done, failed or missing, and what it cost.
- Read a few transcripts: `aic render runs/chat/<model>/t01/r1`.
- `runs/ledger.csv` lists every attempt, `runs/limit_incidents.csv` every rate-limit
  pause.
- Then `aic export` and measure the features with
  [ai-intelligibility](https://github.com/thomashikaru/ai-intelligibility).
