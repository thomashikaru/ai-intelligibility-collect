"""Collected runs -> one table of turn-final replies, ready for the feature toolkit.

`aic export runs/ -o replies.jsonl` walks every run under a runs-root and writes one row
per *turn-final reply*: the last assistant text of a turn that does not end on a tool
call (the harness marks these at write time, `is_turn_final`). Those replies are what the
paper analyses. The output loads directly into the feature toolkit
(https://github.com/thomashikaru/ai-intelligibility) as a table:

    data:
      kind: table
      path: replies.jsonl
      text_col: text
      id_col: id
      group_cols: [model_key, setting]
      register_col: setting
      cluster_col: run_id
      strata_col: seed_id

`--format chat` instead writes one conversation per line (`messages` in the OpenAI shape,
tool calls included), for the toolkit's `chat_jsonl` input or any other use.

Which runs are included: `complete`, `refusal` and `budget_cap` runs; their finished
turns are ordinary data. `error` runs and runs still marked `running` are skipped and
listed. Each row carries `status_of_run` so an analysis can drop the others too.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

INCLUDED_STATUSES = frozenset({"complete", "refusal", "budget_cap"})


@dataclass
class ExportResult:
    replies: list[dict] = field(default_factory=list)
    conversations: list[dict] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _read_events(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def find_runs(root: Path) -> list[Path]:
    """Every run directory under `root` (a folder holding meta.json and transcript.jsonl)."""
    return sorted(p.parent for p in Path(root).rglob("meta.json")
                  if (p.parent / "transcript.jsonl").exists()
                  and not any(part.startswith(".retired") for part in p.parts))


# Some models occasionally write their reasoning into the visible reply instead of the
# thinking channel: a "Thinking Process:" heading, a numbered plan with indented notes,
# then the answer glued onto the last plan line ("...their energy.Oh, Gion at 5 AM...").
# The block is not the model's reply to the user, so `--strip-leaked-reasoning` cuts it;
# the run data is untouched. The paper's exports used it.
_LEAK_HEAD = re.compile(r"^\s*\**\s*thinking process\s*:?\s*\**\s*$", re.I)
_LEAK_ITEM = re.compile(r"^\s*\d+\.\s")
_LEAK_GLUE = re.compile(r"[.!?)](?=[\"*“'A-Z])")


def strip_leaked_reasoning(text: str) -> tuple[str, int]:
    """(reply without a leading "Thinking Process:" block, words removed).

    The block is the heading line plus every following line that is blank, a numbered
    item or indented. The answer starts inside the block's last non-blank line, right
    after the first sentence-final mark that runs straight into a capital, quote or
    asterisk. A text without that shape is returned unchanged (0 words removed)."""
    lines = text.split("\n")
    if not lines or not _LEAK_HEAD.match(lines[0]):
        return text, 0
    i = 1
    while i < len(lines) and (not lines[i].strip() or _LEAK_ITEM.match(lines[i])
                              or lines[i][:1] in (" ", "\t")):
        i += 1
    filled = [j for j in range(i) if lines[j].strip()]
    last = filled[-1]
    glue = _LEAK_GLUE.search(lines[last]) if last > 0 else None
    if glue is None:
        return text, 0
    head = "\n".join(lines[:last] + [lines[last][:glue.end()]])
    rest = "\n".join([lines[last][glue.end():]] + lines[last + 1:])
    return rest, len(head.split())


def _check_turn_finals(run_id: str, setting: str, events: list[dict],
                       issues: list[str]) -> None:
    """What the harness promised: one turn-final reply per chat or essay turn, at most
    one per code turn (a code turn that ends on a tool call has none, which is data)."""
    finals = Counter((e.get("session_idx", 1), e["turn_idx"])
                     for e in events if e.get("is_turn_final"))
    turns = sorted({(e.get("session_idx", 1), e["turn_idx"]) for e in events
                    if e.get("role") == "assistant"
                    and e.get("event_type") in ("message", "refusal")})
    for turn in turns:
        n = finals[turn]
        if setting != "code" and n != 1:
            raise AssertionError(f"{run_id}: turn {turn[1]} has {n} turn-final replies, "
                                 "expected exactly 1")
        if setting == "code" and n == 0:
            issues.append(f"{run_id}: code turn {turn[1]} produced no turn-final reply")
        if n > 1:
            raise AssertionError(f"{run_id}: turn {turn[1]} has {n} turn-final replies")


def _conversation(meta: dict, events: list[dict]) -> dict:
    """The run as one OpenAI-shaped conversation: user turns, assistant text, tool calls
    and their results, in order. Thinking is left out (it is not shown to the user)."""
    messages: list[dict] = []
    for e in events:
        role, kind = e.get("role"), e.get("event_type")
        if kind in ("message", "refusal") and role in ("human_sim", "user", "assistant"):
            messages.append({"role": "assistant" if role == "assistant" else "user",
                             "content": e.get("text") or ""})
        elif kind == "tool_use":
            # Recorded as "<tool name> <JSON input>".
            name, _, args = (e.get("text") or "").partition(" ")
            call_id = f"call_{e['idx']}"
            messages.append({"role": "assistant", "content": None, "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": name, "arguments": args or "{}"}}]})
        elif kind == "tool_result":
            last_call = next((m["tool_calls"][0]["id"] for m in reversed(messages)
                              if m.get("tool_calls")), None)
            messages.append({"role": "tool", "tool_call_id": last_call,
                             "content": e.get("text") or ""})
    return {"id": meta["run_id"], "model_key": meta["model_key"],
            "setting": meta["setting"], "seed_id": meta["seed_id"], "rep": meta["rep"],
            "status_of_run": meta["status"], "messages": messages}


def export_runs(root: Path, strip_leaks: bool = False,
                include_statuses: frozenset[str] = INCLUDED_STATUSES) -> ExportResult:
    result = ExportResult()
    for run_dir in find_runs(Path(root)):
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        run_id = meta["run_id"]
        if meta["status"] not in include_statuses:
            result.skipped.append({"run_id": run_id, "reason": f"status={meta['status']}"})
            continue
        events = _read_events(run_dir / "transcript.jsonl")
        setting = meta["setting"]
        _check_turn_finals(run_id, setting, events, result.issues)
        result.conversations.append(_conversation(meta, events))

        stopping = meta["request_config"].get("stopping_rule", {})
        n_turns = meta["assistant_turns"]
        for reply in (e for e in events if e.get("is_turn_final")):
            text = reply.get("text") or ""
            if not text.strip():
                result.issues.append(f"{run_id}: turn {reply['turn_idx']} reply is empty")
                continue
            if strip_leaks:
                text, n = strip_leaked_reasoning(text)
                if n:
                    result.issues.append(f"{run_id}: turn {reply['turn_idx']}: leaked "
                                         f"reasoning block cut ({n} words)")
            turn = reply["turn_idx"]
            session = reply.get("session_idx", 1)
            result.replies.append({
                "id": f"{run_id}:s{session}t{turn}" if session > 1 else f"{run_id}:t{turn}",
                "text": text,
                "run_id": run_id,
                "setting": setting,
                "model_key": meta["model_key"],
                "model_api_id": meta["model_api_id"],
                "provider": meta.get("provider"),
                "seed_id": meta["seed_id"],
                "rep": meta["rep"],
                "turn_idx": turn,
                "session_idx": session,
                "turn_role": reply.get("turn_role", "work"),
                "n_turns_in_run": n_turns,
                "frac_of_turns": turn / n_turns if n_turns else None,
                "cum_output_tokens_at_turn": reply.get("cum_output_tokens"),
                "target_output_tokens": stopping.get("target_output_tokens"),
                "status_of_run": meta["status"],
                "stop_cause": meta.get("stop_cause"),
                "track": meta.get("track"),
                "started_at": meta["started_at"],
                "agent_version": meta.get("cli_version"),
                "harness_version": meta.get("harness_version"),
            })
    return result


def write_export(result: ExportResult, out: Path, fmt: str = "replies") -> Path:
    """Write `replies` rows (.jsonl, .csv or .parquet by extension) or `chat` lines."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = result.conversations if fmt == "chat" else result.replies
    if out.suffix == ".parquet":
        import pandas as pd  # optional: pip install pandas pyarrow
        pd.DataFrame(rows).to_parquet(out, index=False)
    elif out.suffix == ".csv":
        if fmt == "chat":
            raise ValueError("the chat format is JSON lines only")
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["id", "text"])
            writer.writeheader()
            writer.writerows(rows)
    else:
        with out.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out
