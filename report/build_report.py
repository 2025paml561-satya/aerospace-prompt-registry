"""Build report.pdf from report/REPORT.md.

    python report/build_report.py [--edge "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"]

Tables marked {{TOKEN_TABLE}}, {{RESULTS_TABLE}}, {{VERSION_TABLE}} and {{REPAIR_TABLE}} are generated from the registry
and eval/results/summary.csv, so the report cannot drift from the result files. Needs: pip install markdown.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from registry.registry import Registry  # noqa: E402
from token_count import ENCODING, count  # noqa: E402

MODELS = [("gpt-oss-20b", "gpt-oss-20b"), ("qwen3-27b", "Qwen3 27B"), ("deepseek-r1-1.5b", "DeepSeek-R1-Distill 1.5B")]
TASK_METRIC = {
    "defect_extractor": "field exact / list F1",
    "defect_classifier": "severity acc / macro-F1",
    "airworthiness_validator": "verdict acc / macro-F1",
    "release_summariser": "status acc / phrases",
}
CSS = """
@page { size: A4; margin: 14mm 14mm 14mm 14mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.6pt; line-height: 1.36; color: #111; }
h1 { font-size: 16pt; margin: 0 0 4px; } h2 { font-size: 12.5pt; margin: 12px 0 4px; border-bottom: 1px solid #bbb; }
h3 { font-size: 10.5pt; margin: 8px 0 3px; } p { margin: 4px 0; } ul { margin: 3px 0 3px 18px; padding: 0; }
table { border-collapse: collapse; margin: 5px 0; width: 100%; font-size: 8.3pt; }
th, td { border: 1px solid #999; padding: 2px 4px; text-align: left; vertical-align: top; } th { background: #eee; }
code { font-family: Consolas, monospace; font-size: 8.4pt; background: #f3f3f3; padding: 0 2px; }
pre { background: #f6f6f6; padding: 4px 6px; font-size: 8pt; white-space: pre-wrap; margin: 4px 0; }
tr, pre, .flow { page-break-inside: avoid; }
.sub { color: #444; font-size: 9pt; margin-bottom: 6px; }
.flow { display: flex; align-items: center; gap: 4px; margin: 6px 0; font-size: 8.3pt; }
.flow div.b { border: 1px solid #335; border-radius: 4px; padding: 4px 6px; background: #eef2fa; text-align: center; flex: 1; }
.flow span { font-size: 12pt; }
"""


def load_summary() -> dict[tuple[str, str, str], dict[str, str]]:
    path = ROOT / "eval" / "results" / "summary.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["model"], r["prompt"], r["version"]): r for r in csv.DictReader(f)}


def f(v: str | None, nd: int = 2) -> str:
    if v in (None, ""):
        return "-"
    try:
        return f"{float(v):.{nd}f}"
    except ValueError:
        return v


def token_table(reg: Registry) -> str:
    rows = ["| Prompt id | Role | Version(s) | Tokens (latest) | Input schema | Output schema |", "|---|---|---|---|---|---|"]
    total = 0
    for pid, versions in reg.list():
        spec = reg.get(pid)
        counts = [f"{v}: {count(reg.static_text(reg.get(pid, v)))}" for v in versions]
        n = count(reg.static_text(spec))
        total += n
        rows.append(f"| `{pid}` | {spec['task_type']} | {', '.join(counts)} | {n} | `{spec['input_schema'].split('.')[-1]}` | "
                    f"`{spec['output_schema'].split('.')[-1]}` |")
    rows.append(f"| **Total** | | | **{total}** (tiktoken `{ENCODING}`) | | |")
    return "\n".join(rows)


def task_metric(pid: str, r: dict[str, str]) -> str:
    if pid == "defect_extractor":
        return f"{f(r['field_exact_mean'])} / {f(r['set_f1_mean'])}"
    if pid == "release_summariser":
        return f"{f(r['label_accuracy'])} / {f(r['rubric_must_include'])}"
    return f"{f(r['label_accuracy'])} / {f(r['label_macro_f1'])}"


def results_table(reg: Registry, s: dict) -> str:
    rows = ["| Prompt (version) | Model | Valid 1st / after repair | Task metric | All fields correct | p50 / p95 s | Tokens in / out | Est. cost |",
            "|---|---|---|---|---|---|---|---|"]
    for pid, _ in reg.list():
        v = reg.latest(pid)
        for key, label in MODELS:
            r = s.get((key, pid, v))
            if r is None:
                rows.append(f"| `{pid}` ({v}) | {label} | pending | | | | | |")
                continue
            cost = f"${float(r['est_cost_usd']):.4f}" if r.get("est_cost_usd") else "n/a"
            rows.append(f"| `{pid}` ({v}) {TASK_METRIC[pid]} | {label} | {f(r['valid_first_pass'])} / {f(r['valid_after_repair'])} | "
                        f"{task_metric(pid, r)} | {f(r['case_all_correct'])} | {f(r['latency_p50_s'], 1)} / {f(r['latency_p95_s'], 1)} | "
                        f"{f(r['tokens_in_mean'], 0)} / {f(r['tokens_out_mean'], 0)} | {cost} |")
    return "\n".join(rows)


def version_table(s: dict) -> str:
    rows = ["| Model | Version | Valid 1st pass | Business-rule errors | Severity acc | Macro-F1 | Field exact | All fields correct | Tokens in |",
            "|---|---|---|---|---|---|---|---|---|"]
    for key, label in MODELS:
        for v in ("1.0.0", "1.1.0"):
            r = s.get((key, "defect_classifier", v))
            if r is None:
                rows.append(f"| {label} | {v} | pending | | | | | | |")
                continue
            rows.append(f"| {label} | {v} | {f(r['valid_first_pass'])} | {r['err_business_rule']} | {f(r['label_accuracy'])} | "
                        f"{f(r['label_macro_f1'])} | {f(r['field_exact_mean'])} | {f(r['case_all_correct'])} | {f(r['tokens_in_mean'], 0)} |")
    return "\n".join(rows)


def repair_table() -> str:
    """First-pass error types and repair outcomes, summed over all prompts per model."""
    rows = ["| Model | Calls | JSON parse | Schema structure | Business rule | Repaired OK | Still invalid |", "|---|---|---|---|---|---|---|"]
    for key, label in MODELS:
        logs = sorted((ROOT / "eval" / "results" / key).glob("*.jsonl"))
        data = [json.loads(line) for p in logs for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not data:
            rows.append(f"| {label} | pending | | | | | |")
            continue
        et = [d["first_error_type"] for d in data]
        fixed = sum(1 for d in data if not d["valid_first"] and d["valid_final"])
        bad = sum(1 for d in data if not d["valid_final"])
        rows.append(f"| {label} | {len(data)} | {et.count('json_parse')} | {et.count('schema_structure')} | {et.count('business_rule')} | {fixed} | {bad} |")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", default=r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    ap.add_argument("--out", default=str(ROOT / "report.pdf"))
    ap.add_argument("--src", default=str(ROOT / "report" / "REPORT.md"))
    args = ap.parse_args()
    reg, s = Registry(), load_summary()
    text = Path(args.src).read_text(encoding="utf-8-sig")
    text = (text.replace("{{TOKEN_TABLE}}", token_table(reg)).replace("{{RESULTS_TABLE}}", results_table(reg, s))
                .replace("{{VERSION_TABLE}}", version_table(s)).replace("{{REPAIR_TABLE}}", repair_table()))
    html = markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html"])
    page = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "report.html"
        src.write_text(page, encoding="utf-8")
        subprocess.run([args.edge, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={Path(args.out).resolve()}", src.as_uri()], check=True, timeout=120)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())



