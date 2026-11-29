import json
import re
from pathlib import Path

import pytest

from eval.evaluate import STAGES, build_input, check_golden, gold_output, load_golden, run
from eval.llm import FakeClient
from eval.metrics import extract_json, macro_f1, percentile, set_f1
from registry.registry import Registry

REG = Registry()
CASES = load_golden()


def test_golden_set_meets_the_brief():
    assert len(CASES) >= 20
    assert sum(c["difficulty"] == "adversarial" or c["category"] in ("missing_info", "ambiguous") for c in CASES) >= 4
    assert check_golden(REG, CASES) == []


def _oracle(prompt_id):
    """A fake model that answers with the gold output of the case whose input appears in the prompt."""
    applicable = [c for c in CASES if prompt_id in c.get("stages", STAGES)]

    def reply(messages):
        user = messages[-1]["content"]
        for c in applicable:
            if json.dumps(json.loads(json.dumps(build_input(prompt_id, c))), separators=(",", ":")) not in _compact(user):
                continue
            gold = gold_output(prompt_id, c)
            if prompt_id == "release_summariser":
                text = " ".join(gold["must_include"])
                return json.dumps(dict(headline=f"Summary for {text}"[:100].ljust(10, "."), status=gold["status"],
                                       summary=f"{text}. " + "Detail follows the validated record. " * 2,
                                       actions=["Follow the record"], follow_up_owner=gold["follow_up_owner"]))
            return json.dumps(gold)
        raise AssertionError("no matching case")
    return reply


def _compact(prompt_text: str) -> str:
    match = re.search(r"(?:Entry|Record|Case): (\{.*\})\n", prompt_text)
    return json.dumps(json.loads(match.group(1)), separators=(",", ":"))

@pytest.mark.parametrize("prompt_id", ["defect_extractor", "defect_classifier", "airworthiness_validator"])
def test_oracle_scores_perfectly(prompt_id, tmp_path):
    s = run(REG, FakeClient(_oracle(prompt_id)), "fake", prompt_id, REG.latest(prompt_id), CASES, repair=False, out_dir=tmp_path)
    assert s["valid_first_pass"] == 1.0 and s["case_all_correct"] == 1.0 and s["label_accuracy"] == 1.0
    assert (tmp_path / "fake" / f"{prompt_id}@{REG.latest(prompt_id)}.jsonl").exists()


def test_repair_is_reported_separately(tmp_path):
    good = _oracle("defect_classifier")
    state = {"n": 0}

    def flaky(messages):
        if messages[-1]["content"].startswith("Your previous answer was rejected"):
            return good(messages[:-2])
        state["n"] += 1
        return "I think this is severe." if state["n"] % 2 else good(messages)

    s = run(REG, FakeClient(flaky), "fake", "defect_classifier", "1.1.0", CASES, repair=True, out_dir=tmp_path)
    assert s["valid_first_pass"] < 1.0
    assert s["valid_after_repair"] == 1.0
    assert s["err_json_parse"] > 0


def test_business_rule_errors_are_distinguished(tmp_path):
    def bad(messages):
        return json.dumps(dict(severity="AOG", deferrable=True, mel_category="C", mel_reference="21-51-01", rectify_by_days=10,
                               repeat_defect=False, escalation_team="MCC", confidence=0.9,
                               rationale="This text is long enough to pass the length constraint."))
    s = run(REG, FakeClient(bad), "fake", "defect_classifier", "1.1.0", CASES, repair=False, out_dir=tmp_path)
    assert s["err_business_rule"] > 0 and s["valid_first_pass"] == 0.0


def test_metric_helpers():
    assert extract_json('text ```json\n{"a": {"b": 1}}\n``` tail') == {"a": {"b": 1}}
    assert set_f1(["a", "b"], ["a"]) == pytest.approx(2 / 3)
    assert set_f1([], []) == 1.0
    assert macro_f1([("x", "x"), ("y", "x")]) == pytest.approx((2 / 3 + 0) / 2)
    assert percentile([1, 2, 3, 4, 5], 0.95) == pytest.approx(4.8)

