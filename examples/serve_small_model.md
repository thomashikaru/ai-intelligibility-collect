# Serving the small open models

The five small models (Llama 3.1 8B base and instruct; OLMo 3 7B base, instruct and
think) run on your own machine, in the chat and essay settings only. The toolkit talks
to any OpenAI-compatible server at `http://127.0.0.1:18000/v1` (the `selfhost-*`
providers). Serve **one model at a time**; the server must answer to the model's
`api_id` from `aic show models` (for example `allenai/Olmo-3-7B-Instruct`).

## What the paper did

- **Weights**: 8-bit MLX (8 bits, group size 64) for all five, from the revisions pinned
  in the registry (`weights_revision`). OLMo 3 base, OLMo 3 Think and Llama 3.1 base were
  converted locally with `mlx_lm.convert`; the two instruct models came from the
  `mlx-community` 8-bit uploads, whose chat templates match the pinned revisions.
- **Server**: mlx-lm 0.32.0's server on an Apple-silicon Mac, wrapped by
  [mlx_serve.py](mlx_serve.py), which answers only to the model's name, sets each repository's
  sampling settings (temperature 0.6; top-p 0.9 for Llama, 0.95 for OLMo), reports why
  a text completion stopped, and splits OLMo Think's reasoning from its reply.

```bash
# in a separate environment (mlx-lm is not a dependency of this toolkit)
python -m venv ~/mlx-env && ~/mlx-env/bin/pip install "mlx-lm==0.32.0"
~/mlx-env/bin/python -m mlx_lm.convert --hf-path allenai/Olmo-3-1025-7B \
    --revision a81bae42db3975be1671e27b9c9a56da1a9f980f -q --q-bits 8 --q-group-size 64 \
    --mlx-path ~/mlx-models/olmo-3-7b-base-8bit
~/mlx-env/bin/python examples/mlx_serve.py --key olmo-3-7b-base --weights ~/mlx-models/olmo-3-7b-base-8bit
```

Check the flags against `mlx_lm.convert --help` for your version. Llama 3.1 needs permission
on Hugging Face: accept its licence there and log in (`hf auth login`) before
downloading.

Then, in another terminal, collect as usual (no key needed; these models cost nothing):

```yaml
# aic.yaml
matrix:
  models: [olmo-3-7b-base]
  settings: [chat, essay]
```

```bash
uv run aic check-models olmo-3-7b-base
uv run aic run
```

## Other servers

vLLM, llama.cpp's server or Ollama also work if they serve the same name on port 18000
(or change `upstream` in `aic.yaml`'s `providers:`). Things to match, or results will
differ from the paper's:

- **Sampling**: the repository's own settings (above), not the server's default (often
  temperature 0).
- **Chat template**: the repository's, applied by the server, for the instruct models.
  Base models get plain text through `/v1/completions`; the server must report
  `stop_reason` as vLLM does for those (the toolkit reads it).
- **OLMo 3 Think**: the reasoning before `</think>` must come back in a separate
  `reasoning` (or `reasoning_content`) field, not in the reply text. vLLM's reasoning
  parsers do this.
- **Precision**: the paper used 8-bit weights; full precision gives somewhat different
  text.
