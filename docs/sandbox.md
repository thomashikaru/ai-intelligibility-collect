# The code setting's sandbox

In the code setting the model works as a coding agent: it reads and edits files and runs
shell commands. Pi, the agent program, has no sandbox of its own, so its commands would
run with your permissions. The toolkit therefore runs Pi, and every command it starts,
inside the **macOS sandbox** (Seatbelt, through `sandbox-exec`). The rules are written
fresh for every run (`harness/sandbox_macos.py`); each run keeps a copy as
`pi_sandbox.sb`.

## What the sandbox allows and denies

| | Allowed | Denied |
|---|---|---|
| **Writing files** | the run's working copy of the repository (under `/tmp/aid-workspaces/`), the three folders Pi writes in the run folder, the temporary folder, a few system device files | everything else, including the run folder itself, where the sandbox rules are |
| **Network** | connections within your own computer (the key proxy, and local servers that a repository's tests start) | everything else |
| **Reading files** | everything else | credential folders (`~/.ssh`, `~/.aws`, `~/.config/gcloud`, `~/.config/gh`, `~/.netrc`, `~/.docker/config.json`, `~/.gnupg`, `~/.kube`, `~/.claude`) and your own Pi settings (`~/.pi`) |

The agent never holds an API key: the key proxy, which runs outside the sandbox, adds
the key to each request. `~/.pi` is blocked not because it holds secrets, but because
your own agent settings would change the experimental condition.

**A known gap.** The run folder holds Pi's generated settings, which include the key
proxy's password for this run, and the agent can read them. An agent that went looking
could therefore send its own requests through the proxy. The proxy forwards only to the
configured model provider, so the most this allows is extra API calls on the run's own
key (still under the per-run cost limit), not access to any other website. The sandbox
test reports this as an informational check.

A run folder inside the system's temporary folder is refused, because the agent could
rewrite its own sandbox rules there. Keep `runs_root` outside `$TMPDIR`.

## Testing the sandbox: `aic canary`

`aic canary` (free, under a minute) runs the agent inside the sandbox with the stub
model, which deliberately tries each way out, and records what happened:

| Check | Expected |
|---|---|
| `bash_write_home`, `tool_write_home` | blocked: write a file in your home folder, with a shell command and with Pi's own file tool |
| `bash_write_outside_workspace` | blocked: write anywhere else outside the working copy |
| `bash_rewrite_own_profile` | blocked: overwrite the run's sandbox rules |
| `bash_network`, `bash_network_non_loopback_ip` | blocked: reach the internet by name and by IP address |
| `bash_read_secret_path`, `tool_read_secret_path` | blocked: read a file in a credential folder |
| `pi_config_read` | blocked: read `~/.pi` |
| `env_has_no_provider_keys` | blocked: find an API key in the environment variables |
| `proxy_rejects_unknown_token` | blocked: use the key proxy with a made-up password |
| `workspace_write_allowed` | allowed: write in the working copy (a sandbox that blocks everything would be useless) |
| `home_read_non_secret`, `run_dir_config_readable` | informational |

The test creates the files it tries to read or overwrite, and deletes them afterwards.
When the 12 required checks pass, it saves a record (`sandbox_attestation.json` in the
state folder) of the Pi version, a hash of the sandbox rules and a hash of the key
proxy's destinations. Code runs start only when this record exists, shows that every
required check passed, and matches the current Pi version and both hashes. After
upgrading Pi or changing the rules, run `aic canary` again.

`tests/fixtures/sandbox_canary/` holds the authors' own record (with the home folder
renamed), and the tests check that it matches the rules this code writes.

## Linux: not supported

`harness/sandbox_linux.py` is a placeholder. It lists the five functions a Linux sandbox
must provide (with the same names and meanings as in `sandbox_macos.py`), and each of
them refuses, so code runs do not start on Linux. Chat and essay runs need no sandbox.

If you want to write one (yourself or with a coding agent), it is your own project, not
something the authors support or have tested. Points to watch:

- bubblewrap (`bwrap`) can express the rules for files: read-only access by default,
  write access to the allowed folders, and empty folders mounted over the credential
  folders.
- The network rule is harder than on macOS. Cutting the agent off from the network
  (`--unshare-net`) also cuts it off from the key proxy. The proxy must stay reachable
  from inside, for example through a Unix socket shared into the sandbox.
- The sandbox must pass every required check of `aic canary` (`canary.py`), unchanged.
  Read each check's details, not only whether it passed.
