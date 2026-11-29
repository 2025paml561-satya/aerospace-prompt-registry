"""Count the tokens of every prompt in the registry (static part: system prompt, rules, few-shot examples,
instruction and output-format contract). Proves the 4,000 total / 500 per prompt requirement.

    python token_count.py              # latest version of each prompt
    python token_count.py --all        # every version
Tokenizers: tiktoken o200k_harmony (the gpt-oss-20b tokenizer). Qwen and DeepSeek tokenizers differ by a few percent.
"""
from __future__ import annotations

import argparse
import sys

import tiktoken

from registry.registry import Registry

ENCODING = "o200k_harmony"
MIN_PER_PROMPT = 500
MIN_TOTAL = 4000


def count(text: str) -> int:
    return len(tiktoken.get_encoding(ENCODING).encode(text, disallowed_special=()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="list every version, not only the latest")
    args = ap.parse_args()
    reg = Registry()
    rows, total, ok = [], 0, True
    for pid, versions in reg.list():
        for v in versions if args.all else [versions[-1]]:
            n = count(reg.static_text(reg.get(pid, v)))
            rows.append((pid, v, n))
            if v == versions[-1]:
                total += n
                ok &= n >= MIN_PER_PROMPT
    print(f"tokenizer: tiktoken {ENCODING}")
    print(f"{'prompt':28} {'version':8} {'tokens':>7}")
    for pid, v, n in rows:
        print(f"{pid:28} {v:8} {n:>7}")
    print(f"{'TOTAL (latest versions)':37} {total:>7}")
    ok &= total >= MIN_TOTAL
    print("PASS" if ok else f"FAIL: need >= {MIN_PER_PROMPT} per prompt and >= {MIN_TOTAL} in total")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
