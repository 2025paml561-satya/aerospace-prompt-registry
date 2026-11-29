import pytest

from registry.registry import Registry, RegistryError


@pytest.fixture(scope="module")
def reg():
    return Registry()


def test_four_prompts_and_a_second_version(reg):
    listing = dict(reg.list())
    assert len(listing) >= 4
    assert any(len(v) >= 2 for v in listing.values())
    assert reg.latest("defect_classifier") == "1.1.0"


def test_get_unknown_raises(reg):
    with pytest.raises(RegistryError):
        reg.get("nope")
    with pytest.raises(RegistryError):
        reg.get("defect_classifier", version="9.9.9")


def test_every_few_shot_is_valid_against_its_schemas(reg):
    for pid, versions in reg.list():
        for v in versions:
            spec = reg.get(pid, v)
            for shot in spec["few_shots"]:
                spec.input_model.model_validate(shot["input"])
                spec.output_model.model_validate(shot["output"])


def test_render_validates_input_and_resolves_variant(reg):
    inputs = dict(entry_id="E001", raw_text="VT-XAB A320 pack 1 fault light on during climb", reported_by="pilot",
                  reported_date="2026-05-01")
    r = reg.render("defect_extractor", model="gpt-oss-20b", **inputs)
    assert r.messages[0]["role"] == "system" and "VT-XAB" in r.messages[1]["content"]
    assert r.variant["reasoning_effort"] == "low"
    assert r.params["max_tokens"] == 1500
    with pytest.raises(Exception):
        reg.render("defect_extractor", **{**inputs, "entry_id": "bad"})
