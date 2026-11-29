"""Run every (model, prompt) pair that has no result file yet, wait out provider daily quotas, then rebuild the
summary and the report.

    python scripts/run_remaining.py [--start-at "2026-11-30 12:35"] [--until "2026-11-30 22:00"] [--wait-min 30]
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
PAIRS = [("qwen3-27b", "release_summariser"), ("gpt-oss-20b", "defect_extractor"), ("gpt-oss-20b", "release_summariser")]
LOG = ROOT / "eval" / "run_remaining.log"


def log(msg: str) -> None:
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def done(model: str, prompt: str) -> bool:
    return any((ROOT / "eval" / "results" / model).glob(f"{prompt}@*.jsonl"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-at", help="wait until this time before the first run (YYYY-MM-DD HH:MM)")
    ap.add_argument("--until", default="2026-11-30 22:00", help="give up after this time (YYYY-MM-DD HH:MM)")
    ap.add_argument("--wait-min", type=int, default=30, help="minutes to wait after a quota stop")
    args = ap.parse_args()
    stop_at = dt.datetime.fromisoformat(args.until)
    if args.start_at:
        start = dt.datetime.fromisoformat(args.start_at)
        log(f"waiting until {start}")
        while dt.datetime.now() < start:
            time.sleep(60)
    log("start")
    while True:
        pending = [p for p in PAIRS if not done(*p)]
        if not pending:
            break
        quota_hit = False
        for model, prompt in pending:
            log(f"run {model} {prompt}")
            r = subprocess.run([PY, "-u", "evaluate.py", "--model", model, "--prompt", prompt, "--repair"], cwd=ROOT,
                               capture_output=True, text=True)
            log(f"exit {r.returncode}: {(r.stdout + r.stderr).strip()[-400:]}")
            if r.returncode == 2:
                quota_hit = True
        if not [p for p in PAIRS if not done(*p)]:
            break
        if dt.datetime.now() >= stop_at:
            log("giving up: still pending " + str([p for p in PAIRS if not done(*p)]))
            return 1
        wait = args.wait_min if quota_hit else 5
        log(f"waiting {wait} min")
        time.sleep(wait * 60)
    r = subprocess.run([PY, "-m", "eval.rebuild_summary"], cwd=ROOT, capture_output=True, text=True)
    log(f"summary rebuilt (exit {r.returncode})")
    r = subprocess.run([PY, "report/build_report.py"], cwd=ROOT, capture_output=True, text=True)
    log(f"report rebuilt (exit {r.returncode})")
    log("all done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

