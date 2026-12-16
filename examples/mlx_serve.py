"""Serve one small open model the way the paper did: mlx-lm's OpenAI-compatible server
on 127.0.0.1:18000, where the `selfhost-*` providers point. Apple silicon only.

Run it with the Python of a separate environment that has mlx-lm (it is not a
dependency of this toolkit; the paper used mlx-lm 0.32.0 with mlx 0.32.3):

    python examples/mlx_serve.py --key olmo-3-7b-instruct --weights path/to/olmo-3-7b-instruct-8bit

The server is used as released, with four changes:

1. It answers only to the model's registry `api_id`. Unchanged, a request naming any
   other model makes the server download and load that model, so a matrix for model A
   could be answered by model B.
2. Sampling defaults come from each repository's generation_config.json (the table
   below). Unchanged, the server's default is temperature 0.
3. A text completion that ends on "stop" also says why: `stop_reason` is the stop
   string when a stop sequence ended it and null at end-of-text (as vLLM reports it).
   The base-model harness reads this field.
4. Olmo 3 Think only: its replies start with reasoning closed by `</think>`, which
   mlx-lm returns as reply text. Here the part before `</think>` goes out in the
   `reasoning` field, so it is stored as thinking and never fed back as history.

The changes patch mlx-lm internals and may need adjusting for other versions.
See examples/serve_small_model.md.
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

# key -> (api_id the server answers to, temperature, top_p)
SERVED = {
    "llama-3-1-8b-instruct": ("meta-llama/Llama-3.1-8B-Instruct", 0.6, 0.9),
    "llama-3-1-8b-base": ("meta-llama/Llama-3.1-8B", 0.6, 0.9),
    "olmo-3-7b-instruct": ("allenai/Olmo-3-7B-Instruct", 0.6, 0.95),
    "olmo-3-7b-think": ("allenai/Olmo-3-7B-Think", 0.6, 0.95),
    # Comes with no sampling settings; takes its Instruct sibling's (the harness also sends
    # them explicitly for this model).
    "olmo-3-7b-base": ("allenai/Olmo-3-1025-7B", 0.6, 0.95),
}
THINK_SPLIT = {"olmo-3-7b-think"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--key", required=True, choices=sorted(SERVED))
    p.add_argument("--weights", required=True, type=Path, help="folder of MLX weights")
    p.add_argument("--port", type=int, default=18000)
    args = p.parse_args()
    api_id, temp, top_p = SERVED[args.key]
    path = args.weights.expanduser().resolve()
    if not (path / "config.json").exists():
        raise SystemExit(f"no weights at {path}")

    from mlx_lm import server

    # 1. one model, by its registry name only
    allowed = {api_id, "default_model"}
    orig_init = server.ModelProvider.__init__
    orig_validate = server.APIHandler.validate_model_parameters

    def init(self, cli_args):
        orig_init(self, cli_args)
        self._model_map[api_id] = str(path)

    def validate(self):
        if self.requested_model not in allowed:
            raise ValueError(f"this server serves only {api_id!r}, not {self.requested_model!r}")
        return orig_validate(self)

    server.ModelProvider.__init__ = init
    server.APIHandler.validate_model_parameters = validate

    # 3. why a text completion stopped
    last = threading.local()
    orig_generate = server.ResponseGenerator.generate

    def generate(self, request, generation_args, progress_callback=None):
        ctx, it = orig_generate(self, request, generation_args, progress_callback)

        def tracked():
            for r in it:
                last.token = getattr(r, "token", None)
                yield r

        last.token = None
        return ctx, tracked()

    orig_response = server.APIHandler.generate_response

    def generate_response(self, *a, **kw):
        resp = orig_response(self, *a, **kw)
        choice = resp["choices"][0]
        if self.object_type == "text_completion" and choice.get("finish_reason") == "stop":
            eos = set(self.response_generator.model_provider.tokenizer.eos_token_ids)
            stops = self.body.get("stop") or []
            stops = [stops] if isinstance(stops, str) else stops
            token = getattr(last, "token", None)
            choice["stop_reason"] = None if (token in eos or not stops) else stops[0]
        return resp

    server.ResponseGenerator.generate = generate
    server.APIHandler.generate_response = generate_response

    # 4. Olmo Think: reasoning before `</think>` goes in the reasoning field
    if args.key in THINK_SPLIT:
        tag = "</think>"
        state = threading.local()
        orig_handle = server.APIHandler.handle_completion
        tagged_response = server.APIHandler.generate_response

        def handle_completion(self, request, stop_words):
            state.open = self.object_type.startswith("chat.completion")
            state.buf = ""
            return orig_handle(self, request, stop_words)

        def split_response(self, text, finish_reason, *a, **kw):
            if getattr(state, "open", False):
                state.buf += text or ""
                if tag in state.buf:
                    reasoning, text = state.buf.split(tag, 1)
                    text = text.lstrip("\n")
                    state.open, state.buf = False, ""
                elif finish_reason is not None:  # never closed: all of it is reasoning
                    reasoning, text, state.buf = state.buf, "", ""
                else:  # hold back what could be the start of the tag
                    keep = len(tag) - 1
                    reasoning, state.buf, text = state.buf[:-keep], state.buf[-keep:], ""
                kw["reasoning_text"] = (kw.get("reasoning_text") or "") + reasoning
            return tagged_response(self, text, finish_reason, *a, **kw)

        server.APIHandler.handle_completion = handle_completion
        server.APIHandler.generate_response = split_response

    sys.argv = ["mlx_lm.server", "--model", str(path), "--host", "127.0.0.1",
                "--port", str(args.port), "--temp", str(temp), "--top-p", str(top_p),
                "--max-tokens", "32000", "--prompt-cache-size", "2"]
    # Bound MLX's buffer pool: with requests batched and another application holding GPU
    # memory, unbounded growth ended in a Metal out-of-memory error.
    import mlx.core as mx
    mx.set_cache_limit(2 * 1024 ** 3)
    print(f"serving {args.key} = {api_id} from {path} (temperature {temp}, top-p {top_p})",
          flush=True)
    server.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
