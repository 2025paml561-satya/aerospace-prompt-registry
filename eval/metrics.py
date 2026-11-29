"""Metrics for the registry evaluation. Pure functions, no model calls."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any

from pydantic import ValidationError


# ---- parsing -----------------------------------------------------------------------------------------------------
def extract_json(text: str) -> Any:
    """Return the first JSON object found in the model text (tolerates code fences and prose around it)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object")


def classify_error(exc: Exception) -> str:
    """json_parse, schema_structure (types, enums, patterns, extra or missing fields) or business_rule."""
    if isinstance(exc, ValidationError):
        types = {e["type"] for e in exc.errors()}
        return "business_rule" if types == {"value_error"} else "schema_structure"
    return "json_parse"


# ---- scalar helpers ----------------------------------------------------------------------------------------------
def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _norm(v: Any) -> Any:
    return v.value if hasattr(v, "value") else v


def set_f1(pred: list[Any], gold: list[Any]) -> float:
    p, g = {str(_norm(x)).lower() for x in pred}, {str(_norm(x)).lower() for x in gold}
    if not p and not g:
        return 1.0
    tp = len(p & g)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(p), tp / len(g)
    return 2 * prec * rec / (prec + rec)


def macro_f1(pairs: list[tuple[Any, Any]]) -> float:
    """pairs of (gold, predicted). Unparseable predictions are passed as None and count as errors."""
    labels = {str(g) for g, _ in pairs}
    if not labels:
        return float("nan")
    scores = []
    for lab in labels:
        tp = sum(1 for g, p in pairs if str(g) == lab and str(p) == lab)
        fp = sum(1 for g, p in pairs if str(g) != lab and str(p) == lab)
        fn = sum(1 for g, p in pairs if str(g) == lab and str(p) != lab)
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores)


# ---- per-case scoring --------------------------------------------------------------------------------------------
def score_case(pred: dict[str, Any] | None, gold: dict[str, Any], eval_cfg: dict[str, Any]) -> dict[str, Any]:
    """Compare one prediction (None when invalid) with the gold output, using the prompt's `eval` block."""
    exact = {f: (pred is not None and _norm(pred.get(f)) == _norm(gold.get(f))) for f in eval_cfg.get("exact_fields", [])}
    sets = {f: (set_f1(pred.get(f, []), gold.get(f, [])) if pred is not None else 0.0) for f in eval_cfg.get("set_fields", [])}
    label_field = eval_cfg.get("label_field")
    out: dict[str, Any] = {
        "exact": exact,
        "set_f1": sets,
        "label_gold": _norm(gold.get(label_field)) if label_field else None,
        "label_pred": _norm(pred.get(label_field)) if (pred is not None and label_field) else None,
        "all_fields_correct": all(exact.values()) and all(v == 1.0 for v in sets.values()),
    }
    must = gold.get("must_include") or []
    if eval_cfg.get("rubric"):
        text = " ".join(str(pred.get(k, "")) + " " + " ".join(pred.get("actions", [])) for k in ("headline", "summary")) if pred else ""
        out["must_include_hit"] = sum(1 for m in must if m.lower() in text.lower()) / len(must) if must else 1.0
        out["must_not_include_hits"] = [m for m in gold.get("must_not_include", []) if m.lower() in text.lower()]
        out["all_fields_correct"] = out["all_fields_correct"] and out["must_include_hit"] == 1.0 and not out["must_not_include_hits"]
    return out


# ---- aggregation -------------------------------------------------------------------------------------------------
def summarise(rows: list[dict[str, Any]], price: dict[str, float | None] | None = None) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    first = sum(r["valid_first"] for r in rows) / n
    final = sum(r["valid_final"] for r in rows) / n
    errors: dict[str, int] = defaultdict(int)
    for r in rows:
        if r["first_error_type"]:
            errors[r["first_error_type"]] += 1
    field_scores = [v for r in rows for v in (r["score"]["exact"].values())]
    set_scores = [v for r in rows for v in r["score"]["set_f1"].values()]
    pairs = [(r["score"]["label_gold"], r["score"]["label_pred"]) for r in rows if r["score"]["label_gold"] is not None]
    lat = [r["latency_s"] for r in rows]
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    cost = None
    if price and price.get("input") is not None and price.get("output") is not None:
        cost = (tin * price["input"] + tout * price["output"]) / 1e6
    rubric = [r["score"]["must_include_hit"] for r in rows if "must_include_hit" in r["score"]]
    return {
        "n": n,
        "valid_first_pass": round(first, 3),
        "valid_after_repair": round(final, 3),
        "err_json_parse": errors["json_parse"],
        "err_schema_structure": errors["schema_structure"],
        "err_business_rule": errors["business_rule"],
        "err_api": sum(1 for r in rows if r.get("api_error")),
        "field_exact_mean": round(sum(field_scores) / len(field_scores), 3) if field_scores else None,
        "set_f1_mean": round(sum(set_scores) / len(set_scores), 3) if set_scores else None,
        "label_accuracy": round(sum(1 for g, p in pairs if str(g) == str(p)) / len(pairs), 3) if pairs else None,
        "label_macro_f1": round(macro_f1(pairs), 3) if pairs else None,
        "case_all_correct": round(sum(r["score"]["all_fields_correct"] for r in rows) / n, 3),
        "rubric_must_include": round(sum(rubric) / len(rubric), 3) if rubric else None,
        "latency_p50_s": round(percentile(lat, 0.5), 2),
        "latency_p95_s": round(percentile(lat, 0.95), 2),
        "tokens_in_mean": round(tin / n, 1),
        "tokens_out_mean": round(tout / n, 1),
        "est_cost_usd": None if cost is None else round(cost, 5),
    }
