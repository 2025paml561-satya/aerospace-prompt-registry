"""Rebuild eval/results/summary.csv from the per-case logs (safe after parallel runs).

    python -m eval.rebuild_summary
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.evaluate import RESULTS, append_summary  # noqa: E402
from eval.llm import load_config  # noqa: E402
from eval.metrics import summarise  # noqa: E402


def main() -> int:
    cfg = load_config()["models"]
    out = RESULTS / "summary.csv"
    if out.exists():
        out.unlink()
    for log in sorted(RESULTS.glob("*/*.jsonl")):
        model = log.parent.name
        prompt, version = log.stem.split("@")
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        price = cfg.get(model, {}).get("price_per_mtok")
        repair = any(r.get("repaired") for r in rows) or True
        append_summary(out, {"model": model, "prompt": prompt, "version": version, "repair_enabled": repair,
                             **summarise(rows, price)})
        print(f"{model:18} {prompt:24} {version}  n={len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
