"""`aic render`: run transcripts as Markdown, for reading by eye.

`transcript.jsonl` is the analysis-facing record: one row per event, tool output cut at
2,000 characters, thinking absent. That is the right shape for analysis and the wrong
shape for a person who wants to read a conversation. This writes one Markdown file per
run (open it in an editor's preview) with:

* the dialogue in order: human turns quoted, assistant prose rendered as the Markdown it
  already is, the turn-final reply marked with that turn's token and time figures;
* every tool call folded into a collapsible block (tool name and a one-line gist
  visible, full input and result on click), so a code run reads as prose with the work
  tucked underneath;
* thinking text where the agent's session log kept it, folded the same way;
* a header with the run's condition and totals from meta.json, and for code runs the
  diffstat of what the agent changed;
* `index.md`, a table of every rendered run.

Retired attempts (`r1.failed-<stamp>`) are rendered too and listed in their own index
section: a partial transcript is still worth reading when the question is what went
wrong. The run directories are never written to.

    aic render                                  # every run under runs/ -> transcripts/
    aic render runs/code/opus-5/c01/r1
    aic render runs/chat/opus-5/t02/r1 --stdout | less
    aic render --full-tools                     # untruncated tool text, from the session log
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_RUNS_ROOT = Path("runs")
DEFAULT_OUT_DIR = Path("transcripts")

RETIRED_MARKERS = (".failed-", ".precalibration-")
GIST_CHARS = 110

# Which input field best identifies a call, per tool. Anything else falls back to the
# first string-valued field, then to the raw JSON.
GIST_KEYS = {
    "Bash": "command", "Read": "file_path", "Edit": "file_path", "Write": "file_path",
    "MultiEdit": "file_path", "NotebookEdit": "notebook_path", "Grep": "pattern",
    "Glob": "pattern", "Task": "description", "Agent": "description", "WebFetch": "url",
    "WebSearch": "query", "Skill": "skill", "TodoWrite": None,
}


# --- loading ---------------------------------------------------------------------------

def is_retired(run_dir: Path) -> bool:
    return any(m in run_dir.name for m in RETIRED_MARKERS)


def retired_suffix(run_dir: Path) -> str:
    """`r1.failed-20260824T181729Z` -> `.failed-20260824T181729Z`; `r1` -> ``."""
    m = re.match(r"r\d+(\..+)$", run_dir.name)
    return m.group(1) if m else ""


def discover_runs(runs_root: Path) -> list[Path]:
    """Conversation runs only: an essay run is a single reply (read it with `aic export`)."""
    return sorted(p.parent for p in runs_root.rglob("meta.json")
                  if json.loads(p.read_text(encoding="utf-8")).get("setting") != "essay")


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    """Rows plus a count of unparseable lines (a run killed mid-write can leave one)."""
    rows, bad = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return rows, bad


def raw_ref_uuid(row: dict) -> str | None:
    ref = row.get("raw_ref")
    if not ref or "#" not in ref:
        return None
    return ref.split("#", 1)[1]


@dataclass
class SessionIndex:
    """What transcript.jsonl left out, pulled from the backend's own session logs.

    `blocks` maps the record uuid a row's `raw_ref` points at to that record's content
    blocks (untruncated tool input and output, plus `is_error`). `thinking_before` maps
    the same uuid to the thinking text that preceded it in the log — thinking lives in
    its own records, which no transcript row references, so it is attached to the next
    record that is referenced. Sidechain (subagent) records are skipped, matching the
    harness's `is_main_loop` filter.
    """

    blocks: dict[str, list[dict]] = field(default_factory=dict)
    thinking_before: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    thinking_total: int = 0
    thinking_with_text: int = 0
    logs: list[str] = field(default_factory=list)


def is_pi_session(rows: list[dict]) -> bool:
    """Pi session files start with a version-3 `session` header; the older CLI session
    files some fixtures use have no such record."""
    return bool(rows) and rows[0].get("type") == "session" and "version" in rows[0]


def _index_pi_session(idx: SessionIndex, rows: list[dict], referenced: set[str]) -> None:
    """Pi entries: `{type: "message", id, message: {role, content, ...}}`. Thinking
    lives *inside* the assistant message (as its own block type, for every vendor that
    returns it), tool calls are `toolCall` blocks, and tool results are separate
    `toolResult` messages. All are re-shaped here into the block types the renderer
    already handles."""
    for rec in rows:
        if rec.get("type") != "message":
            continue
        uuid = rec.get("id")
        msg = rec.get("message") or {}
        role = msg.get("role")
        if role == "assistant":
            blocks = []
            for b in msg.get("content") or []:
                if not isinstance(b, dict):
                    continue
                kind = b.get("type")
                if kind == "thinking":
                    idx.thinking_total += 1
                    text = b.get("thinking") or ""
                    if text.strip():
                        idx.thinking_with_text += 1
                        if uuid in referenced:
                            idx.thinking_before[uuid].append(text)
                elif kind == "text":
                    blocks.append(b)
                elif kind == "toolCall":
                    blocks.append({"type": "tool_use", "id": b.get("id"),
                                   "name": b.get("name"), "input": b.get("arguments")})
            if uuid in referenced:
                idx.blocks[uuid] = blocks
        elif role == "toolResult" and uuid in referenced:
            idx.blocks[uuid] = [{
                "type": "tool_result",
                "tool_use_id": msg.get("toolCallId"),
                "content": msg.get("content"),
                "is_error": bool(msg.get("isError")),
            }]


def _index_cli_session(idx: SessionIndex, rows: list[dict], referenced: set[str]) -> None:
    pending: list[str] = []
    for rec in rows:
        if rec.get("type") not in ("assistant", "user"):
            continue
        if rec.get("isSidechain") or rec.get("parent_tool_use_id") is not None:
            continue
        content = (rec.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "thinking":
                idx.thinking_total += 1
                text = block.get("thinking") or ""
                if text.strip():
                    idx.thinking_with_text += 1
                    pending.append(text)
        uuid = rec.get("uuid")
        if uuid in referenced:
            idx.blocks[uuid] = content
            if pending:
                idx.thinking_before[uuid].extend(pending)
                pending = []


def load_session_index(run_dir: Path, referenced: set[str]) -> SessionIndex:
    idx = SessionIndex()
    for log in sorted(run_dir.glob("cli_session*.jsonl")) + sorted(run_dir.glob("pi_session*.jsonl")):
        idx.logs.append(log.name)
        rows, _ = read_jsonl(log)
        if is_pi_session(rows):
            _index_pi_session(idx, rows, referenced)
        else:
            _index_cli_session(idx, rows, referenced)
    return idx


def block_text(block: dict) -> str:
    """Flatten a tool_result block's content (a string or a list of text blocks)."""
    content = block.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return json.dumps(content) if content is not None else ""


def first_block(blocks: list[dict] | None, kind: str) -> dict | None:
    for b in blocks or []:
        if isinstance(b, dict) and b.get("type") == kind:
            return b
    return None


# --- markdown helpers ------------------------------------------------------------------

def fence(text: str, lang: str = "") -> str:
    """A code fence longer than any backtick run inside, so the content can't close it."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}{lang}\n{text.rstrip()}\n{ticks}"


def blockquote(text: str) -> str:
    return "\n".join(("> " + line) if line.strip() else ">" for line in text.strip().splitlines())


_HEADING_RE = re.compile(r"^(#{1,6})(\s)")


def demote_headings(text: str, by: int = 3) -> str:
    """Push any headings in a message below the document's own Turn/Human/Assistant
    headings, so the editor's outline stays navigable. Fenced code is left alone."""
    out, in_fence, fence_ticks = [], False, ""
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            ticks = re.match(r"^(`{3,}|~{3,})", stripped).group(1)
            if not in_fence:
                in_fence, fence_ticks = True, ticks
            elif ticks[0] == fence_ticks[0] and len(ticks) >= len(fence_ticks):
                in_fence = False
        elif not in_fence:
            m = _HEADING_RE.match(line)
            if m:
                level = min(6, len(m.group(1)) + by)
                line = "#" * level + line[len(m.group(1)):]
        out.append(line)
    return "\n".join(out)


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def fmt_int(n) -> str:
    return f"{int(n):,}" if n is not None else "—"


def fmt_secs(ms) -> str:
    if ms is None:
        return ""
    s = ms / 1000
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.1f} min"


def fmt_span(start: str | None, end: str | None) -> str:
    if not start:
        return "—"
    if not end:
        return f"{start} → (not finished)"
    try:
        t0 = datetime.fromisoformat(start.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(end.replace("Z", "+00:00"))
        mins = (t1 - t0).total_seconds() / 60
        return f"{start} → {end} ({mins:.0f} min)"
    except ValueError:
        return f"{start} → {end}"


# --- rendering -------------------------------------------------------------------------

@dataclass
class ToolCall:
    use: dict | None
    result: dict | None = None


def pair_tool_calls(rows: list[dict], index: SessionIndex | None = None) -> list[tuple[str, object]]:
    """Group each tool_use with its result, in the order the calls were made.

    Results of parallel calls arrive in completion order, not call order — a fast
    `Read` that errors comes back before the `Bash` issued alongside it — so results are
    matched by the `tool_use_id` in the session log whenever the log is there. Without
    a log the earliest still-open call is assumed, which is right for sequential calls.
    An orphan result (no open call) is kept as its own item.
    """
    items: list[tuple[str, object]] = []
    open_calls: list[ToolCall] = []
    by_id: dict[str, ToolCall] = {}
    blocks = index.blocks if index is not None else {}
    for row in rows:
        if row.get("role") == "assistant" and row.get("event_type") == "tool_use":
            call = ToolCall(use=row)
            block = first_block(blocks.get(raw_ref_uuid(row)), "tool_use")
            if block is not None and block.get("id"):
                by_id[block["id"]] = call
            open_calls.append(call)
            items.append(("tool", call))
        elif row.get("role") == "assistant" and row.get("event_type") == "tool_result":
            block = first_block(blocks.get(raw_ref_uuid(row)), "tool_result")
            call = by_id.pop(block.get("tool_use_id"), None) if block is not None else None
            if call is None:
                call = next((c for c in open_calls if c.result is None), None)
            if call is None:
                items.append(("tool", ToolCall(use=None, result=row)))
                continue
            call.result = row
            open_calls = [c for c in open_calls if c.result is None]
        else:
            items.append(("row", row))
    return items


def parse_tool_use(text: str) -> tuple[str, dict | None, str]:
    """`transcript.jsonl` stores a tool call as `<name> <json input>`; the JSON may be
    truncated, in which case it does not parse and the raw text is shown instead."""
    name, _, rest = text.partition(" ")
    try:
        obj = json.loads(rest)
    except json.JSONDecodeError:
        obj = None
    return name, obj if isinstance(obj, dict) else None, rest


def tool_gist(name: str, obj: dict | None, rest: str) -> str:
    val = None
    if obj is not None:
        key = GIST_KEYS.get(name)
        if key:
            val = obj.get(key)
        if val is None and name == "TodoWrite" and isinstance(obj.get("todos"), list):
            val = f"{len(obj['todos'])} items"
        if val is None:
            val = next((v for v in obj.values() if isinstance(v, str) and v.strip()), None)
        if val is None:
            val = json.dumps(obj)
    else:
        val = rest
    val = " ".join(str(val).split())
    return val[:GIST_CHARS] + ("…" if len(val) > GIST_CHARS else "")


def usage_bits(row: dict) -> list[str]:
    bits = []
    if row.get("output_tokens") is not None:
        s = f"{fmt_int(row['output_tokens'])} output tokens"
        if row.get("thinking_tokens"):
            s += f" ({fmt_int(row['thinking_tokens'])} thinking)"
        bits.append(s)
    ctx = sum(row.get(k) or 0 for k in
              ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    if ctx:
        bits.append(f"context {fmt_int(ctx)} tokens")
    if row.get("duration_ms"):
        bits.append(fmt_secs(row["duration_ms"]))
    if row.get("stop_reason") and row["stop_reason"] != "end_turn":
        bits.append(f"stop reason: {row['stop_reason']}")
    return bits


class Renderer:
    def __init__(self, run_dir: Path, *, thinking: bool = True, full_tools: bool = False) -> None:
        self.run_dir = run_dir
        self.meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        self.rows, self.bad_lines = read_jsonl(run_dir / "transcript.jsonl")
        self.show_thinking = thinking
        self.full_tools = full_tools
        referenced = {u for u in (raw_ref_uuid(r) for r in self.rows) if u}
        self.index = load_session_index(run_dir, referenced) if referenced else SessionIndex()

    # -- pieces --

    @property
    def run_id(self) -> str:
        return self.meta.get("run_id") or self.run_dir.name

    @property
    def suffix(self) -> str:
        return retired_suffix(self.run_dir)

    def out_name(self) -> str:
        return f"{self.run_id}{self.suffix}.md"

    def header(self) -> list[str]:
        m = self.meta
        rc = m.get("request_config") or {}
        totals = m.get("usage_totals") or {}
        asst = totals.get("assistant") or {}
        thinking_tokens = asst.get("thinking_tokens")
        out_tokens = fmt_int(m.get("total_output_tokens"))
        if thinking_tokens:
            out_tokens += f" ({fmt_int(thinking_tokens)} thinking)"
        model = m.get("model_reported") or m.get("model_api_id") or "?"
        if m.get("model_key") and m["model_key"] not in model:
            model += f" (key `{m['model_key']}`)"
        status = m.get("status", "?")
        if m.get("stop_cause"):
            status += f" — stop cause: {m['stop_cause']}"
        if self.index.logs:
            if self.index.thinking_total:
                think = (f"{self.index.thinking_with_text} of {self.index.thinking_total} "
                         f"thinking blocks have recoverable text")
            else:
                think = "no thinking blocks in the session log"
        else:
            think = "no session log in this run directory"

        try:
            source = self.run_dir.resolve().relative_to(Path.cwd())
        except ValueError:
            source = self.run_dir
        fields = [
            ("run", self.run_id + (f" — **retired attempt** `{self.suffix}`" if self.suffix else "")),
            ("setting", m.get("setting", "?")),
            ("assistant model", model),
            ("simulated human", m.get("human_sim_api_id", "?")),
            ("seed", f"{m.get('seed_id', '?')}, rep {m.get('rep', '?')}"),
            ("status", status),
            ("assistant turns", fmt_int(m.get("assistant_turns"))),
            ("output tokens", out_tokens),
            *([("tool calls", fmt_int(totals["tool_calls"]))] if "tool_calls" in totals else []),
            ("cost", f"${m['usd_estimate']:.2f}" if m.get("usd_estimate") is not None else "—"),
            ("wall clock", fmt_span(m.get("started_at"), m.get("finished_at"))),
            ("thinking text", think),
            ("harness", f"{m.get('harness_version', '?')} · CLI {m.get('cli_version') or '?'}"),
            ("source", f"`{source}`"),
        ]
        if m.get("error"):
            fields.append(("error", m["error"]))
        if self.bad_lines:
            fields.append(("warning", f"{self.bad_lines} unparseable line(s) in transcript.jsonl skipped"))

        lines = [f"# {self.run_id}", "", "| field | value |", "|---|---|"]
        lines += [f"| {k} | {cell(v)} |" for k, v in fields]
        persona = ((rc.get("human_sim") or {}).get("persona"))
        if persona:
            lines += ["", f"**Simulated human persona:** {persona}"]
        ws = rc.get("workspace") or {}
        if ws.get("base_sha"):
            lines += ["", f"**Workspace:** seed `{ws.get('seed_id', '?')}` at `{ws['base_sha'][:12]}`"
                          + (f", tests via `{ws['effective_test_cmd']}`" if ws.get("effective_test_cmd") else "")]
        return lines

    def thinking_block(self, uuid: str | None, who: str) -> list[str]:
        if not self.show_thinking or not uuid:
            return []
        # pop, not get: several transcript rows can share one uuid (a Pi assistant
        # message holding text and tool calls together), and its thinking must render
        # once, before the first of them.
        texts = self.index.thinking_before.pop(uuid, None)
        if not texts:
            return []
        text = "\n\n---\n\n".join(t.strip() for t in texts)
        words = len(text.split())
        return [
            "<details>",
            f"<summary><i>{who} thinking</i> — {words:,} words</summary>",
            "",
            demote_headings(text),
            "",
            "</details>",
            "",
        ]

    def tool_texts(self, call: ToolCall) -> tuple[str, str, bool | None]:
        """(tool_use text, result text, is_error) — from the session log when asked for
        the untruncated versions and they are there, else from transcript.jsonl."""
        use_text = (call.use or {}).get("text") or ""
        result_text = (call.result or {}).get("text") or ""
        is_error = None
        if call.result is not None:
            block = first_block(self.index.blocks.get(raw_ref_uuid(call.result)), "tool_result")
            if block is not None:
                is_error = bool(block.get("is_error"))
                if self.full_tools:
                    result_text = block_text(block)
        if self.full_tools and call.use is not None:
            block = first_block(self.index.blocks.get(raw_ref_uuid(call.use)), "tool_use")
            if block is not None:
                use_text = f"{block.get('name')} {json.dumps(block.get('input'))}"
        return use_text, result_text, is_error

    def tool_block(self, call: ToolCall) -> list[str]:
        use_text, result_text, is_error = self.tool_texts(call)
        lines: list[str] = []
        if call.use is not None:
            lines += self.thinking_block(raw_ref_uuid(call.use), "assistant")
            name, obj, rest = parse_tool_use(use_text)
            summary = f"<b>{esc(name)}</b> <code>{esc(tool_gist(name, obj, rest))}</code>"
        else:
            name, obj, rest = "(result with no matching call)", None, ""
            summary = f"<b>{esc(name)}</b>"
        if call.result is not None:
            summary += f" · result {len(result_text):,} chars"
            if is_error:
                summary += " · <b>error</b>"
        else:
            summary += " · no result recorded"

        lines += ["<details>", f"<summary>{summary}</summary>", ""]
        if call.use is not None:
            lines += ["**Input**", ""]
            if obj is not None:
                lines += [fence(json.dumps(obj, indent=2, ensure_ascii=False), "json"), ""]
            else:
                lines += [fence(rest or use_text), ""]
        if call.result is not None:
            lines += ["**Result**" + (" (error)" if is_error else ""), "",
                      fence(result_text) if result_text.strip() else "*(empty)*", ""]
            bits = usage_bits(call.result)
            if bits:  # a turn that ended on a tool call carries its usage here
                lines += [f"*turn usage: {' · '.join(bits)}*", ""]
        lines += ["</details>", ""]
        return lines

    def human_block(self, row: dict) -> list[str]:
        lines = ["### Human", ""]
        lines += self.thinking_block(raw_ref_uuid(row), "simulator")
        lines += [blockquote(demote_headings(row.get("text") or "")), ""]
        if row.get("output_tokens") is not None:
            lines += [f"*simulator: {fmt_int(row['output_tokens'])} output tokens*", ""]
        return lines

    def assistant_message(self, row: dict) -> list[str]:
        lines = self.thinking_block(raw_ref_uuid(row), "assistant")
        if row.get("event_type") == "refusal":
            lines += ["**Refusal:**", ""]
        lines += [demote_headings((row.get("text") or "").strip()), ""]
        bits = usage_bits(row)
        if row.get("is_turn_final"):
            lines += [f"*turn-final reply{' · ' if bits else ''}{' · '.join(bits)}*", ""]
        elif bits:
            lines += [f"*turn usage: {' · '.join(bits)}*", ""]
        return lines

    def system_block(self, row: dict) -> list[str]:
        kind = row.get("event_type", "note")
        text = " ".join((row.get("text") or "").split())
        label = f"**{kind}**" if kind != "note" else "note"
        return [f"> {label} — {text}", ""]

    def body(self) -> list[str]:
        lines: list[str] = []
        current_turn = None
        assistant_open = False
        for kind, item in pair_tool_calls(self.rows, self.index):
            row = item.use or item.result if kind == "tool" else item
            turn = row.get("turn_idx")
            if turn != current_turn:
                current_turn = turn
                assistant_open = False
                lines += ["", "---", "", f"## Turn {turn}", ""]
            if kind == "tool" or row.get("role") == "assistant":
                if not assistant_open:
                    lines += ["### Assistant", ""]
                    assistant_open = True
                lines += self.tool_block(item) if kind == "tool" else self.assistant_message(row)
            elif row.get("role") == "human_sim":
                lines += self.human_block(row)
                assistant_open = False
            else:
                lines += self.system_block(row)
        return lines

    def footer(self) -> list[str]:
        diffstat = self.run_dir / "workspace.diffstat.txt"
        if not diffstat.exists():
            return []
        text = diffstat.read_text(encoding="utf-8").strip()
        lines = ["", "---", "", "## Workspace changes", ""]
        if text:
            lines += [fence(text), ""]
        else:
            lines += ["*(no changes)*", ""]
        diff = self.run_dir / "workspace.diff"
        if diff.exists():
            n = sum(1 for _ in diff.open(encoding="utf-8"))
            lines += [f"Full diff: `{diff.name}` ({n:,} lines) in the run directory.", ""]
        return lines

    def render(self) -> str:
        return "\n".join(self.header() + self.body() + self.footer()).rstrip() + "\n"

    def index_row(self, out_file: str) -> dict:
        m, totals = self.meta, self.meta.get("usage_totals") or {}
        return {
            "run_id": self.run_id, "suffix": self.suffix, "setting": m.get("setting", "?"),
            "model_key": m.get("model_key", "?"), "seed_id": m.get("seed_id", "?"),
            "rep": m.get("rep", 0), "status": m.get("status", "?"),
            "stop_cause": m.get("stop_cause") or "", "turns": m.get("assistant_turns"),
            "output_tokens": m.get("total_output_tokens"), "tool_calls": totals.get("tool_calls"),
            "usd": m.get("usd_estimate"),
            "thinking": (f"{self.index.thinking_with_text}/{self.index.thinking_total}"
                         if self.index.thinking_total else "—"),
            "file": out_file,
        }


def render_index(entries: list[dict]) -> str:
    def table(rows: list[dict]) -> list[str]:
        out = ["| run | setting | model | seed | status | turns | output tokens | tool calls | cost | thinking text | file |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in sorted(rows, key=lambda e: (e["setting"], e["model_key"], e["seed_id"], e["rep"], e["suffix"])):
            status = e["status"] + (f" ({e['stop_cause']})" if e["stop_cause"] else "")
            usd = f"${e['usd']:.2f}" if e["usd"] is not None else "—"
            out.append(
                f"| {cell(e['run_id'] + e['suffix'])} | {e['setting']} | {e['model_key']} | {e['seed_id']} "
                f"| {status} | {fmt_int(e['turns'])} | {fmt_int(e['output_tokens'])} "
                f"| {fmt_int(e['tool_calls']) if e['tool_calls'] is not None else '—'} | {usd} "
                f"| {e['thinking']} | [{e['file']}]({e['file']}) |"
            )
        return out

    live = [e for e in entries if not e["suffix"]]
    retired = [e for e in entries if e["suffix"]]
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = ["# Rendered transcripts", "",
             f"{len(live)} runs and {len(retired)} retired attempts, rendered {stamp} by "
             "`aic render`. The *thinking text* column is blocks with "
             "recoverable text over blocks logged.", ""]
    lines += table(live)
    if retired:
        lines += ["", "## Retired attempts", "",
                  "Earlier attempts at a cell that were moved aside when it was rerun "
                  "(`r<rep>.failed-<stamp>`) or superseded by a calibration change "
                  "(`.precalibration-<stamp>`). Not part of the dataset.", ""]
        lines += table(retired)
    return "\n".join(lines) + "\n"


# --- cli -------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="*", type=Path,
                   help="run directories to render (default: every run under --runs-root)")
    p.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="output directory")
    p.add_argument("--stdout", action="store_true", help="print the Markdown instead of writing files")
    p.add_argument("--no-thinking", action="store_true", help="leave thinking text out")
    p.add_argument("--full-tools", action="store_true",
                   help="tool input/output untruncated, read from the session log via raw_ref")
    p.add_argument("--no-index", action="store_true", help="don't write index.md")
    args = p.parse_args(argv)

    run_dirs = args.run_dirs or discover_runs(args.runs_root)
    if not run_dirs:
        print(f"no runs found under {args.runs_root}", file=sys.stderr)
        return 2

    entries, rendered = [], 0
    for run_dir in run_dirs:
        if not (run_dir / "meta.json").exists() or not (run_dir / "transcript.jsonl").exists():
            print(f"  ! skipping {run_dir}: no meta.json + transcript.jsonl", file=sys.stderr)
            continue
        try:
            r = Renderer(run_dir, thinking=not args.no_thinking, full_tools=args.full_tools)
            text = r.render()
        except Exception as e:  # noqa: BLE001 - a bad run must not stop the others
            print(f"  ! failed on {run_dir}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        if args.stdout:
            sys.stdout.write(text)
            sys.stdout.write("\n")
        else:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / r.out_name()).write_text(text, encoding="utf-8")
            entries.append(r.index_row(r.out_name()))
        rendered += 1

    if not args.stdout:
        if entries and not args.no_index and not args.run_dirs:
            (args.out / "index.md").write_text(render_index(entries), encoding="utf-8")
        print(f"rendered {rendered} run(s) -> {args.out}"
              + ("" if args.no_index or args.run_dirs else f" (index: {args.out / 'index.md'})"),
              file=sys.stderr)
    return 0 if rendered else 1


