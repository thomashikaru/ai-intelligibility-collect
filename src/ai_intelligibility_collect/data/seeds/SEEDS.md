# Seeds: how they were chosen and checked

27 fixed stimuli: 10 code seeds (`repos.json`) for the code setting, 10 chat seeds
(`chat_topics.json`) for the chat setting, and 7 essay assignments (`essay/`, from the
PERSUADE 2.0 corpus; licence in `LICENSE-PERSUADE.md`).

**Verified 2026-08-20:** all 20 chat and code seeds. Every code-seed repository was
cloned, checked against its pinned commit, and had its `test_cmd` run offline (10/10
pass). The paper's data uses c01, c03, c04, c05 and c06 (c02 is left out because its
diff is mostly regenerated Cython output; c07 to c10 are spares) and all ten chat seeds.

## Part A — Code seeds

Every repository below meets these criteria:

- public on GitHub, under an MIT, Apache-2.0 or BSD licence (checked in the repository's
  own `LICENSE` file, not GitHub's label);
- written in Python, JavaScript or TypeScript;
- 500 to 8,000 lines of its own source code (not counting copied-in, generated or test
  code);
- a test suite that runs fully offline (no network, database, Docker or GPU) with few
  dependencies;
- fewer than 5,000 GitHub stars, so that models are unlikely to have memorized fixes
  for its bugs;
- a real history of development, not a tutorial or teaching example.

Each repository was cloned and its `test_cmd` run to confirm that the tests pass
before it was chosen (`test_output_summary` in `repos.json`; see Verification below).

The target mix was about 7 Python to 3 JavaScript/TypeScript; the result is exactly 7/3.

| Seed | Repo | Lang | LOC | Stars | Domain |
|------|------|------|-----|-------|--------|
| c01 | alichtman/shallow-backup | python | 2143 | 1334 | cli / file backup |
| c02 | python-constraint/python-constraint | python | 3235 | 518 | algorithmic / CSP solver |
| c03 | funkybob/stencil | python | 555 | 58 | text processing / template engine |
| c04 | fabiocaccamo/python-fsutil | python | 1750 | 269 | file utilities |
| c05 | con2/emrichen | python | 1682 | 110 | text processing / config templating |
| c06 | obijywk/grilops | python | 2575 | 84 | games / grid-puzzle constraint library |
| c07 | LordDarkula/chess_py | python | 2509 | 13 | games / board-game engine |
| c08 | harrisiirak/cron-parser | typescript | 2945 | 1491 | parsers |
| c09 | cookpete/auto-changelog | javascript | 901 | 1391 | cli / git tooling |
| c10 | website-scraper/node-website-scraper | javascript | 1791 | 1749 | small web scrapers |

**c01 — shallow-backup.** A dotfile/package-list/app-config backup CLI with real,
multi-year organic history. Its tests exercise an isolated `FAKE_HOME_DIR` fixture and
real local `git` operations via GitPython, so an agent working on it touches genuine
file-copy and git-wrapper logic without any risk to the sandbox's real home directory.
Chosen for being robust, fast (`pytest` in 2.6s), and in a different domain from
c02/c03.

**c02 — python-constraint.** A general CSP backtracking-solver library with history
back to 2005 — dense algorithmic code (multiple solver strategies, n-queens/sudoku/
crosswords examples) that gives a bug-finding agent real logic to work with rather than
boilerplate. Its default test command fails only on an unrelated code-coverage check
against compiled Cython artifacts absent from a source checkout (`--no-cov` fixes it;
all 52 tests always passed). Deliberately a different domain from c01 (an algorithmic
library rather than a CLI tool). Not used in the paper's data: an agent's work on it
regenerates the compiled Cython output, so its diff is mostly build output.

**c03 — stencil.** A minimalist, zero-dependency, single-file Django-style template
engine (tokenizer + expression evaluator + tag system for if/for/include/extends). Its
entire implementation is one readable file, which makes bugs in its parser and
variable scoping easy enough to find. Extremely fast test suite (0.03s). Chosen for its simplicity and
speed.

**c04 — python-fsutil.** A high-level filesystem-operations library (path/glob
helpers, archive create/extract, atomic ops, permissions, metadata) with a thorough
168-test suite. Five tests that perform real HTTPS GETs are excluded via `-k`; the rest
is pure local-filesystem testing. Distinct "utility library" flavor vs. c01's CLI-tool
flavor, despite both touching the filesystem.

**c05 — emrichen.** A YAML/JSON template engine implementing CloudFormation/
Kubernetes-style intrinsic tags (`!Var`, `!Loop`, `!If`, `!Format`, `!Base64`, …) as
~40 small, similarly-shaped tag-handler modules over a shared parser/context. Good
many places for bugs precisely because of that repetition — many independent
implementations of a similar interface, plus one shared core that many features
depend on.

**c06 — grilops.** A grid-logic-puzzle library (sudoku, slitherlink, nurikabe, …)
built on the Z3 SMT solver. Because solving itself is delegated to Z3, this repo's
own bugs live in constraint *encoding* — a different kind of bug from c02's
from-scratch backtracking solver, despite both being "constraint satisfaction" by
theme.

**c07 — chess_py.** A dependency-free chess engine (board/move-generation/notation/
AI-scaffolding) with an extremely low star count (13), minimizing any risk of a model
having memorized a known fix for one of its bugs. Tests import the package directly
from the repo root with zero install step beyond `pytest` itself.

**c08 — cron-parser.** A cron-expression/crontab parser and scheduler (date math, DST
edge cases, field validation) with a large, thorough test suite (337 tests, 100%
branch coverage) and organic history since 2014. Covers the "parsers" domain on the
TypeScript side.

**c09 — auto-changelog.** A CLI tool that generates `CHANGELOG.md` from git tag/commit
history, with real string/template/semver logic. Its default `npm test` script's
`posttest` hook runs `npm audit` (network); `test_cmd` uses `npm run tests-only`
instead, which is the fully offline equivalent producing an identical pass/fail
signal.

**c10 — node-website-scraper.** A plugin-based recursive website downloader/scraper.
All HTTP in its test suite is intercepted via `nock` with `nock.disableNetConnect()`
explicitly set, so the suite is fully offline despite the domain. Fills the "small web
scrapers" domain slot, which no Python candidate covered as cleanly.

### Domains not represented

The intended list of domains included "data cleaning and transformation"; none of
the verified candidates cleanly fit that label on their own (the constraint-solver
seeds are closer to "algorithmic/games" than to data transformation). Not treated as a
blocker — the achieved spread (templating x2, file-utilities x2, games/algorithmic x3,
parsing/CLI/scraping x3 across languages) is still broad, and forcing a "data transformation"
label onto a repo that doesn't earn it would be worse than leaving the slot uncovered.

### Rejected candidates (representative, not exhaustive)

- `manuphatak/pureyaml`, `paulhtremblay/rtf2xml`, `illuin-tech/configue` — vendored
  parser-generator / over LOC budget / under LOC floor, respectively.
- `mar10/pyftpsync` — `tests/test_sftp.py` fails to import under modern `paramiko`;
  `tests/test_cli.py` fails because pytest's own argv leaks into the CLI's usage
  string. Its tests do not pass on a fresh checkout.
- `vuolter/deplicate`, `NaPs/Marty` — no test suite at all.
- `jeffsieu/py-sudoku`, `roukaour/sudoku`, `gamescomputersplay/sudoku-solver` — no
  test suite (or only bare `assert` statements, not a runnable suite).
- `facundoolano/google-play-scraper` — `npm test` makes live requests to the real
  Google Play Store; fails the no-network requirement.
- `prettymuchbryce/easystarjs` — real source under the 500 LOC floor once `dist/` is
  excluded; tests require headless Chrome via `karma-chrome-launcher`.
- `mikeckennedy/markdown-subtemplate`, `Edinburgh-Genome-Foundry/Flametree` — fully
  verified (tests pass, license/LOC/stars all in range) but dropped in favor of c03/c05
  and c01/c04 respectively to avoid three near-duplicate "templating" or "file-utility"
  seeds crowding out domain diversity.
- `josefjadrny/js-chess-engine`, `jshttp/cookie` — fully verified JS/TS spares, not
  selected: js-chess-engine would have domain-duplicated c07 (chess); cookie's real
  source is a single 531-line file, with less room for bugs than c08-c10.

## Part B — Chat seeds

10 conversation topics spanning six registers (everyday life x2, opinions x2,
hypotheticals x2, advice-seeking x2, storytelling x1, light factual curiosity x1),
sourced from public icebreaker/conversation-starter lists (source URL recorded per
entry in `chat_topics.json`). Deliberately avoids medical/legal topics that trigger
heavy safety framing in assistant replies — the goal is ordinary conversational prose,
not refusal or hedging behavior.

| Seed | Topic | Register |
|------|-------|----------|
| t01 | picking up a new hobby as an adult | everyday life |
| t02 | renting vs. buying a home right now | opinion |
| t03 | hypothetical: finding a briefcase of cash | hypothetical |
| t04 | advice on a possible career change | advice-seeking |
| t05 | collaborative improvised storytelling | storytelling |
| t06 | light factual curiosity about everyday phenomena | light factual curiosity |
| t07 | logistics and stress of moving to a new city | everyday life |
| t08 | opinion: watching movies/shows at sped-up playback | opinion |
| t09 | hypothetical: swapping lives with a stranger for a day | hypothetical |
| t10 | advice on getting a first dog | advice-seeking |

Each entry's `opening_message` is written in the voice of its `persona` (natural,
conversational phrasing — not a raw question-list item) so it reads as a real first
human turn rather than a survey prompt; personas vary tone, formality, capitalization
habits, and message length across the set (deliberately varied but mundane) so the
simulator's typing style is not confounded with topic.

## Verification

All 10 code seeds: a mirror-exists check, an archive checksum check (`aic fetch-seeds`
repeats both), and an offline `install_cmd` + `test_cmd` run in an isolated venv
(Python) or a local `npm install`/`npm ci` (JavaScript/TypeScript). Result: **10/10
pass.**

`chat_topics.json` — 10/10 entries, JSON-valid, all fields (`seed_id`, `topic`,
`opening_message`, `persona`, `source`) populated.
