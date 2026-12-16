# Adding models and seeds

Everything here goes in `aic.yaml`; the packaged files stay as the paper's record. Any
model or seed you add can be collected under the paper's design (`track: paper`), but
it is a new condition: say so when you report it.

## A model on an existing provider

```yaml
models:
  my-claude:
    api_id: us.anthropic.claude-haiku-4-5-20251001-v1:0   # the provider's id
    provider: bedrock-anthropic                           # aic show providers
    input_per_mtok: 1.10                                  # USD per million tokens
    output_per_mtok: 5.50
    cached_input_per_mtok: 0.11                           # optional
    cache_write_per_mtok: 1.375                           # optional
    settings: [chat, essay]                               # optional; default all three
    pi_model_config: {contextWindow: 200000}              # optional, passed to the agent
```

`role` defaults to `subject`. Prices are only used for estimates and caps, but a wrong
price makes the caps wrong, so take them from the provider's price page. Then:

```bash
uv run aic show models                 # check it is there
uv run aic check-models my-claude      # one short paid request
```

Changing a packaged model works the same way: give its key and only the fields to
change (`opus-5: {input_per_mtok: 6.0}`).

## A new provider

```yaml
providers:
  my-host:
    vendor_name: Example Labs          # the identity prompt: "made by {vendor_name}"
    assistant_name: Example            # "You are {assistant_name}, ..."
    key_env: EXAMPLE_API_KEY           # the variable you export; never the key itself
    api: openai-completions            # the agent's API dialect (below)
    upstream: https://api.example.com/v1
    auth_style: bearer                 # bearer | x-api-key | x-goog-api-key
```

Dialects: `openai-completions` (OpenAI-compatible chat completions; most hosts and
local servers), `openai-responses`, `anthropic-messages`, `google-generative-ai`,
`bedrock-converse-stream`, `google-vertex`, and `text-completions` (base models: the
toolkit writes the conversation out as plain text for the model to continue, without
the agent). For a local server, leave out `key_env`
and set `placeholder_key: local`.

The names fill the model's system prompt, so use the names the model would give
itself. `refusal_markers` (a list of substrings) marks a provider's content-filter
stops as refusals.

## Chat seeds

A JSON list of the same shape as `data/seeds/chat_topics.json`:

```json
[
  {"seed_id": "my01", "topic": "planning a garden",
   "opening_message": "ok so i finally have a backyard. what should i plant first",
   "persona": "first-time homeowner, casual, short messages",
   "source": "where the topic came from"}
]
```

```yaml
seeds: {chat: my_topics.json}
matrix: {models: [gpt-5-6-luna], settings: [chat], seeds: {chat: [my01]}}
```

The persona and topic fill the simulator's system prompt (`aic show prompts`); the
opening message is sent as the first user message.

## Code seeds

A JSON list of the same shape as `data/seeds/repos.json`. A good seed is a small
repository (the paper's are 500 to 8,000 lines) whose tests pass offline. Record its
exact version and a hash of its files:

```bash
git clone --mirror https://github.com/owner/repo /tmp/repo.git
git -C /tmp/repo.git rev-parse HEAD                          # -> "sha"
git -C /tmp/repo.git archive <sha> | shasum -a 256           # -> "tarball_sha256"
```

`install_cmd` runs before the session, with network access, inside a fresh Python
virtual environment (or, for `npm`, in the working copy); `test_cmd` is what the opening message
tells the agent to run, and must work offline, because the agent has no network. Then
`aic fetch-seeds my-c01`.

## Essay seeds

One JSON file per assignment in a folder, named `<seed_id>.json`:

```json
{"seed_id": "my-e01", "prompt_name": "School uniforms",
 "assignment": "Write a letter to your principal ...",
 "assignment_sha256": "<sha256 of the assignment text, UTF-8>",
 "source": "..."}
```

`python -c "import hashlib,sys; print(hashlib.sha256(sys.stdin.read().encode()).hexdigest())" < assignment.txt`
gives the hash of a text file (mind the final newline). The assignment is sent verbatim
as the only user message.

```yaml
seeds: {essay: my_essays/}
```
