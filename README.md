# Aerospace line-maintenance prompt registry (PCAM ZG516, Assignment 2, Part B)

A small, production-shaped **prompt registry** for one aerospace workflow: turning a free-text defect entry from a
pilot, cabin crew member or technician into a structured record, a severity and MEL deferral decision, a rule check, and a
shift-handover note. Four chained prompts, each with versioned YAML, Pydantic v2 input and output schemas, a business-rule
validator, a golden set, and a harness that compares three open-weight models.

> All data is synthetic. See [`data/DATA_STATEMENT.md`](data/DATA_STATEMENT.md). The MEL excerpt and the rules R1 to R8 are a
> simplified exercise model, not any operator's approved procedure.

## Workflow

```
raw logbook entry
   -> defect_extractor          (extraction)     -> DefectExtraction
   -> defect_classifier         (classification) -> severity, MEL category, escalation   [2 versions]
   -> airworthiness_validator   (validation)     -> approve / reject / escalate + violated rules R1..R8
   -> release_summariser        (generation)     -> status, owner, handover note
```

## Layout

```
registry/prompts/<id>/<semver>.yaml   one file per prompt version (id, version, owner, description, task_type,
                                      input_schema, output_schema, system_prompt, rules, few_shots, template,
                                      model_variants, default_params, changelog, created_at, eval)
registry/registry.py                  Registry.list / versions / latest / get / render / static_text
schemas/*.py                          Pydantic v2 input and output models, with business-rule validators
data/golden_set.jsonl                 20 cases (stages, difficulty and category tags, gold output per prompt)
data/DATA_STATEMENT.md
eval/evaluate.py, eval/metrics.py     harness and metrics;  eval/llm.py  OpenAI-compatible client
eval/results/                         per-case logs (<model>/<prompt>@<version>.jsonl) and summary.csv
models/config.yaml                    endpoint, model id, quantisation, hardware and price for each model
token_count.py                        proves the 4,000 total / 500 per prompt requirement
tests/                                offline tests with a fake model (no network)
```

## Setup

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
setx GROQ_API_KEY "<key>"            # gpt-oss-20b and Qwen are served by Groq
setx OPENROUTER_API_KEY "<key>"      # DeepSeek, or point models/config.yaml at any OpenAI-compatible endpoint
```

## Reproduce the evaluation (one command)

```
python evaluate.py --model <gpt-oss-20b | qwen3-27b | deepseek-v3 | all> --prompt <id | all> --prompt-version <semver> [--repair]
python evaluate.py --model all --prompt all --all-versions --repair      # everything in the report
python evaluate.py --check-golden                                         # golden set vs schemas, no model call
python token_count.py --all                                               # token counts per prompt
python -m pytest -q tests                                                 # offline tests
```

Temperature is 0 and the request seed is fixed (`models/config.yaml`). Hosted providers do not promise bit-identical output,
so a rerun can differ on a few cases. Per-case logs keep the raw first answer and the error text of every failure.

## Registry API

```python
from registry.registry import Registry
reg = Registry()
reg.list()                                           # [(prompt_id, [versions])]
spec = reg.get("defect_classifier", version="1.1.0") # latest when version is omitted
r = reg.render("defect_classifier", version="1.1.0", model="gpt-oss-20b",
               extraction={...}, discovery_date="2026-05-01", prior_defects_same_ata_10d=0)
r.messages, r.params, r.variant                      # model variant resolved (reasoning effort, token limit, ...)
```

`render` validates the inputs with the prompt's input schema before anything is sent to a model. Model-specific changes
(reasoning effort, token limits, stripping `<think>` tags) live in each prompt's `model_variants`, not in code.

## Schemas and business rules

| Schema | Business rule enforced by a validator |
|---|---|
| `DefectExtraction` | R8: `missing_fields` must list exactly the mandatory fields (registration, ATA chapter, symptom) that are null; `none` cannot be combined with another safety keyword |
| `ClassifierOutput` | R1/R5: AOG is not deferrable and goes to MCC. R4: a repeat defect is not deferrable and goes to ENGINEERING. R3: a deferral needs a MEL category, reference and the matching interval (B 3, C 10, D 120 days) |
| `ValidatorOutput` | approve has no violated rules and does not block release; escalate names a team; rules are not repeated |
| `SummariserOutput` | blocked or escalated needs a follow-up owner; released has none |

Output models forbid extra fields, so an invented field counts as a schema failure.

## Golden set

20 hand-written cases, with the stage and the gold output for each prompt. Categories include hydraulics, flight controls,
landing gear, engine, repeat defects, authorisation, missing information, ambiguous classification, prompt injection inside a
defect report, two out-of-scope requests and one long entry. Prompts are scored independently: the input of each prompt is built
from the gold output of the previous stage, so one prompt's mistake cannot affect the next prompt's score.

Ground truth: each expected output was derived by applying rules R1 to R8 and the MEL excerpt to the case, field by field; the
reason is in the gold rationale. `python evaluate.py --check-golden` validates every gold record against the schemas, and the offline
tests check that a model returning the gold outputs scores 1.0. The author reviewed the cases against the rules.

## Results

See `eval/results/summary.csv` and the report (`report.pdf`, built with `python report/build_report.py`).
The signed declaration is `Part_B_declaration.pdf`.

