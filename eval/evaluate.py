"""Evaluate registry prompts on the golden set.

One command per run:
    python evaluate.py --model gpt-oss-20b --prompt defect_classifier --prompt-version 1.1.0
Everything for the report:
    python evaluate.py --model all --prompt all --all-versions --repair
Check the golden set against the schemas without calling a model:
    python evaluate.py --check-golden

Each prompt is scored on its own: upstream inputs come from the gold records of the golden set, so one prompt's
mistake cannot hide or inflate another prompt's score. Per-case logs go to eval/results/<model>/<prompt>@<version>.jsonl,
one summary row per run to eval/results/summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.llm import FakeClient, OpenAICompatClient, QuotaExhausted, load_config  # noqa: E402
from eval.metrics import classify_error, extract_json, score_case, summarise  # noqa: E402
from registry.registry import Registry  # noqa: E402

GOLDEN = ROOT / "data" / "golden_set.jsonl"
RESULTS = ROOT / "eval" / "results"
STAGES = {
    "defect_extractor": "extraction",
    "defect_classifier": "classification",
    "airworthiness_validator": "validation",
    "release_summariser": "summary",
}


# ---- golden set --------------------------------------------------------------------------------------------------
def load_golden(path: Path = GOLDEN) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_input(prompt_id: str, case: dict[str, Any]) -> dict[str, Any]:
    ctx, gold = case["context"], case["gold"]
    if prompt_id == "defect_extractor":
        return {"entry_id": f"E{int(case['id'][1:]):03d}", "raw_text": case["raw_text"],
                "reported_by": ctx["reported_by"], "reported_date": ctx["reported_date"]}
    if prompt_id == "defect_classifier":
        return {"extraction": gold["extraction"], "discovery_date": ctx["discovery_date"],
                "prior_defects_same_ata_10d": ctx["prior_defects_same_ata_10d"]}
    if prompt_id == "airworthiness_validator":
        return {"extraction": gold["extraction"], "classification": gold["classification"],
                "proposed_action": ctx["proposed_action"], "proposed_by": ctx["proposed_by"]}
    if prompt_id == "release_summariser":
        return {"extraction": gold["extraction"], "classification": gold["classification"],
                "validation": gold["validation"], "proposed_action": ctx["proposed_action"], "shift": ctx["shift"]}
    raise KeyError(prompt_id)


def gold_output(prompt_id: str, case: dict[str, Any]) -> dict[str, Any]:
    return case["gold"][STAGES[prompt_id]]


def check_golden(reg: Registry, cases: list[dict[str, Any]]) -> list[str]:
    """Validate every gold record against the schemas. Returns a list of problems (empty when all is well)."""
    problems: list[str] = []
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        problems.append("duplicate case ids")
    for c in cases:
        for pid in c.get("stages", list(STAGES)):
            spec = reg.get(pid)
            try:
                spec.input_model.model_validate(build_input(pid, c))
                gold = dict(gold_output(pid, c))
                gold.pop("must_include", None), gold.pop("must_not_include", None)
                if pid == "release_summariser":
                    continue  # gold summary holds status, owner and required phrases, not a full note
                spec.output_model.model_validate(gold)
            except (ValidationError, KeyError) as e:
                problems.append(f"{c['id']} / {pid}: {str(e)[:200]}")
    return problems


# ---- one run -----------------------------------------------------------------------------------------------------
def repair_messages(messages: list[dict[str, str]], bad_text: str, error: str) -> list[dict[str, str]]:
    return messages + [
        {"role": "assistant", "content": bad_text[:3000]},
        {"role": "user", "content": f"Your previous answer was rejected: {error[:600]}\n"
                                    "Return ONLY the corrected JSON object that conforms to the schema."},
    ]


def run_case(reg: Registry, client: Any, prompt_id: str, version: str, model: str, case: dict[str, Any],
             repair: bool) -> dict[str, Any]:
    spec = reg.get(prompt_id, version)
    rendered = reg.render(prompt_id, version, model, **build_input(prompt_id, case))
    res = client.chat(rendered.messages, rendered.params, rendered.variant)
    row: dict[str, Any] = {
        "case_id": case["id"], "category": case["category"], "difficulty": case["difficulty"],
        "prompt": prompt_id, "version": version, "model": model,
        "latency_s": res.latency_s, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
        "api_error": res.error, "first_error_type": None, "first_error": None, "repaired": False,
        "valid_first": False, "valid_final": False, "output": None, "raw_first": res.text[:1500],
    }

    def parse(text: str) -> tuple[Any, Exception | None]:
        try:
            return spec.output_model.model_validate(extract_json(text)), None
        except Exception as e:  # json or pydantic errors
            return None, e

    parsed, err = (None, RuntimeError(res.error)) if res.error else parse(res.text)
    if err is None:
        row["valid_first"] = row["valid_final"] = True
    else:
        row["first_error_type"] = "api_error" if res.error else classify_error(err)
        row["first_error"] = str(err)[:400]
        if repair and not res.error:
            res2 = client.chat(repair_messages(rendered.messages, res.text, str(err)), rendered.params, rendered.variant)
            row["repaired"] = True
            row["input_tokens"] += res2.input_tokens
            row["output_tokens"] += res2.output_tokens
            row["latency_total_s"] = res.latency_s + res2.latency_s
            parsed, err2 = (None, RuntimeError(res2.error)) if res2.error else parse(res2.text)
            row["valid_final"] = err2 is None
            if err2 is not None:
                row["final_error"] = str(err2)[:400]
    out = json.loads(parsed.model_dump_json()) if parsed is not None else None
    row["output"] = out
    gold = gold_output(prompt_id, case)
    row["score"] = score_case(out, gold, spec["eval"])
    row["gold"] = gold
    # latency reported to the summary is the first call only; repair latency is kept in latency_total_s
    return row


def run(reg: Registry, client: Any, model: str, prompt_id: str, version: str, cases: list[dict[str, Any]],
        repair: bool, out_dir: Path, price: dict | None = None) -> dict[str, Any]:
    from eval.metrics import summarise
    selected = [c for c in cases if prompt_id in c.get("stages", list(STAGES))]
    rows = [run_case(reg, client, prompt_id, version, model, c, repair) for c in selected]
    folder = out_dir / model
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prompt_id}@{version}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    summary = {"model": model, "prompt": prompt_id, "version": version, "repair_enabled": repair, **summarise(rows, price)}
    return summary


def append_summary(path: Path, summary: dict[str, Any]) -> None:
    """Write one row, replacing an earlier row for the same model, prompt and version."""
    rows: list[dict[str, Any]] = []
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    key = (summary["model"], summary["prompt"], summary["version"])
    rows = [r for r in rows if (r["model"], r["prompt"], r["version"]) != key]
    rows.append({k: ("" if v is None else v) for k, v in summary.items()})
    fields = list(summary.keys())
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ---- command line ------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="model key from models/config.yaml, or 'all'")
    ap.add_argument("--prompt", default="all", help="prompt id, or 'all'")
    ap.add_argument("--prompt-version", "--version", dest="version", help="semver; default is the latest")
    ap.add_argument("--all-versions", action="store_true", help="run every version of the selected prompts")
    ap.add_argument("--repair", action="store_true", help="one repair re-prompt after a failed first pass (reported separately)")
    ap.add_argument("--golden", default=str(GOLDEN))
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--limit", type=int, help="only the first N cases (smoke test)")
    ap.add_argument("--check-golden", action="store_true", help="validate the golden set against the schemas and exit")
    args = ap.parse_args(argv)

    reg = Registry()
    cases = load_golden(Path(args.golden))
    if args.limit:
        cases = cases[: args.limit]
    if args.check_golden:
        problems = check_golden(reg, cases)
        print(f"{len(cases)} cases checked, {len(problems)} problems")
        for p in problems:
            print(" -", p)
        return 1 if problems else 0
    if not args.model:
        ap.error("--model is required")

    cfg = load_config()
    models = list(cfg["models"]) if args.model == "all" else [args.model]
    prompts = [p for p, _ in reg.list()] if args.prompt == "all" else [args.prompt]
    out_dir = Path(args.out)
    exit_code = 0
    for m in models:
        client = OpenAICompatClient(m, cfg)
        for pid in prompts:
            versions = reg.versions(pid) if args.all_versions else [args.version or reg.latest(pid)]
            for v in versions:
                try:
                    s = run(reg, client, m, pid, v, cases, args.repair, out_dir, cfg["models"][m].get("price_per_mtok"))
                except QuotaExhausted as e:
                    print(f"STOPPED {m} {pid} {v}: {e}\nNothing was written for this run; earlier results are kept.")
                    return 2
                append_summary(out_dir / "summary.csv", s)
                print(f"{m:14} {pid:24} {v:6} n={s['n']:2} valid1={s['valid_first_pass']} validR={s['valid_after_repair']} "
                      f"acc={s['label_accuracy']} f1={s['label_macro_f1']} p95={s['latency_p95_s']}s")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
