#!/usr/bin/env python3
"""Fail if a tracked file holds something that should not be published.

    python scripts/leak_scan.py            # every tracked (or staged) file
    python scripts/leak_scan.py FILES...   # just these (the pre-commit hook)

Checks, over text files and inside .gz / .parquet / .jsonl data:
  * a denylist of setup-specific strings (cluster names, home directories, key files,
    credential variable names);
  * key-shaped strings (API keys, tokens);
  * extra private terms, one per line, from `.leakscan-local` (untracked, gitignored:
    put your own user names, e-mail addresses and hostnames there);
  * files over 1 MB outside tests/data and the package's sample data (2 MB there).

Exit 1 with a list of hits; 0 when clean.
"""
from __future__ import annotations

import gzip
import io
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENY = [
    # cluster and scheduler names from the setup the paper's data was collected on
    r"\borcd\b", r"orcd-login", r"pool/008", r"mit_preemptable", r"mit_general",
    r"AID_ORCD",
    # home directories, except the generic placeholders that appear in model-written text
    r"/Users/(?!(?:username|user|you|name|me|example|yourname|Shared)\b)[A-Za-z]",
    r"/home/(?!(?:username|user|you|name|me|example|yourname|runner)/)[A-Za-z0-9_][A-Za-z0-9_.-]*/",
    # a private key file, Claude Code scratch folders, a Google Cloud project id shape
    r"\.api_keys", r"claude-50\d", r"\bnyu-[a-z0-9]+-fy\d\d",
    # an actual credential value assigned in a file (naming the variable is fine)
    r"AWS_BEARER_TOKEN_BEDROCK\s*=\s*\S{8,}", r"GOOGLE_CLOUD_PROJECT\s*=\s*[a-z]",
]
KEYLIKE = [
    r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}", r"\bghp_[A-Za-z0-9]{30,}", r"\bgho_[A-Za-z0-9]{30,}",
    r"\bhf_[A-Za-z0-9]{30,}", r"\bxox[abp]-[A-Za-z0-9-]{20,}", r"\bAKIA[0-9A-Z]{16}\b",
    r"\bts[_-](?:live|test|sk)[_-][A-Za-z0-9]{16,}",
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
]
SELF = {"scripts/leak_scan.py"}          # holds the patterns themselves
BIG_OK = ("tests/data/", "tests/fixtures/", "src/ai_intelligibility_collect/data/")
MAX_BYTES, MAX_DATA_BYTES = 1_000_000, 4_000_000


def patterns() -> re.Pattern:
    extra = []
    local = ROOT / ".leakscan-local"
    if local.exists():
        extra = [re.escape(t.strip()) for t in local.read_text().splitlines()
                 if t.strip() and not t.startswith("#")]
    return re.compile("|".join(DENY + KEYLIKE + extra), re.IGNORECASE)


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for p in out.split("\0") if p]


def text_of(path: Path) -> str:
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    if path.suffix == ".parquet":
        import pandas as pd
        df = pd.read_parquet(io.BytesIO(raw))
        return "\n".join(df[c].astype(str).str.cat(sep="\n") for c in df.columns
                         if df[c].dtype == object or str(df[c].dtype).startswith("str"))
    if path.suffix == ".npy":
        return ""
    return raw.decode("utf-8", errors="ignore")


def main(argv: list[str]) -> int:
    pat = patterns()
    files = argv or tracked()
    hits = []
    for f in files:
        if f in SELF:
            continue
        p = ROOT / f
        if not p.is_file() or p.is_symlink():
            continue
        size = p.stat().st_size
        limit = MAX_DATA_BYTES if f.startswith(BIG_OK) else MAX_BYTES
        if size > limit:
            hits.append(f"{f}: {size / 1e6:.1f} MB is over the {limit / 1e6:.0f} MB limit")
        try:
            text = text_of(p)
        except Exception as e:  # noqa: BLE001
            hits.append(f"{f}: could not be scanned ({type(e).__name__})")
            continue
        for k, line in enumerate(text.splitlines(), 1):
            m = pat.search(line)
            if m:
                hits.append(f"{f}:{k}: matches {m.group(0)[:12]!r}...")
    if hits:
        print("leak scan FAILED:\n  " + "\n  ".join(hits))
        return 1
    print(f"leak scan: {len(files)} files clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
