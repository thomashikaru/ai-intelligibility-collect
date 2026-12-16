# Costs and spending limits

## Limits on spending

- **Spend cap per account** (`spend.cap_usd`, or `spend.caps` per account). An account
  is what pays: a key variable (`AWS_BEARER_TOKEN_BEDROCK`, `OPENAI_API_KEY`, ...) or a
  Google Cloud project (`gcp:GOOGLE_CLOUD_PROJECT`). There is **no default**: `run`,
  `run-one` and `check-models` refuse to start (exit code 8) until a cap covers every
  account they would bill.
- The cap counts **everything ever recorded** in the record of spending (`spend.csv`
  in the state folder; `aic doctor` shows where), across every runs folder, plus what
  this command is projected to cost. It is checked before the command starts and again before every run.
- **Per-run cap** (`spend.max_usd_per_run`, the paper's 40 USD): a run that reaches it
  stops as `budget_cap` and keeps its turns.
- **Per-command cap** (`spend.max_total_usd` or `--max-total-usd`): `aic run` starts no
  new run once it has spent this much.

All amounts are **list-price estimates** computed from the token counts the provider
returns (`pricing.py`, prices in the registry with the date they were read). Your
provider's bill is the record of what was actually charged. Prices change: check them
before a large run.

## Estimating

`aic estimate` projects the cost of the matrix in `aic.yaml` without sending anything.
Beside each projection it shows what the paper's own runs of that model cost, scaled to
the same number of runs. The projection assumes that the input grows with the
conversation at every turn, and is deliberately on the high side (for GPT-5.6 Luna it
is about 2.5 to 6 times what the paper paid).

## What the paper paid

List-price estimates from the paper's runs, simulator included: 10 chat runs, 5 code
runs and 70 essays per model. The small local models cost nothing.

| Model | Chat | Code | Essay | Total |
|---|---|---|---|---|
| Claude Sonnet 5 | 2.16 | 15.22 | 1.01 | 18.39 |
| Claude Opus 5 | 5.21 | 53.53 | 3.04 | 61.78 |
| Claude Opus 5.5 | 3.23 | 12.35 | 2.05 | 17.63 |
| Claude Fable 5 | 8.35 | 39.98 | 3.65 | 51.98 |
| GPT-5.6 Luna | 0.64 | 0.53 | 0.04 | 1.21 |
| GPT-5.6 Terra | 1.67 | 3.32 | 0.36 | 5.35 |
| GPT-5.6 Sol | 2.42 | 6.49 | 0.73 | 9.64 |
| GLM-5 | 0.98 | 29.59 | 0.11 | 30.68 |
| Kimi K2.5 | 0.74 | 12.36 | 0.09 | 13.19 |
| Gemini 4 Hydrogen | 2.04 | 5.18 | 0.72 | 7.94 |
| Gemini 4 Neon | 3.71 | 14.13 | 1.84 | 19.68 |
| Gemini 4 Argon | 3.37 | 18.94 | 1.01 | 23.32 |
| Gemini 4 Carbon | 4.29 | 24.18 | 1.53 | 30.00 |
| **All** | **38.81** | **235.80** | **16.18** | **290.79** |

USD. The values are in `data/paper_costs.yaml`. Code runs vary most: an agent that
reads many files or reruns a test suite many times costs several times more than one
that does not.
