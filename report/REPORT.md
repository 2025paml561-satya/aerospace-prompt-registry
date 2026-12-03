# Versioned prompt registry for aircraft defect handling

<div class="sub" markdown="1">
PCAM ZG516 Applied Generative AI, Assignment 2, Part B (individual). Satya Prakash, 2025paml561.
Repository: https://github.com/2025paml561-satya/aerospace-prompt-registry. All data is synthetic (section 1.4).
</div>

## 1. Anchor

### 1.1 Organisation and domain
I work as a software developer at an aircraft manufacturer, in the team that supports the evaluation and review of modification
requests (service bulletins) raised against our aircraft. A request is reviewed and then accepted or rejected, and the effort
depends on whether the change is major or minor. Across the industry, many service bulletins are triggered by **in-service defect
reports**: an operator's line-maintenance team records a defect, and repeated or safety-relevant defects reach the manufacturer. This project models the first step of that chain, the operator-side handling of one defect entry, because it is the
source data our review depends on and because its rules (safety keywords, Minimum Equipment List deferral, repeat-defect
review, authorisation) can be written down exactly. It is a **simulation**: I do not work in an airline maintenance-control
room, and the procedure (LMC-07, rules R1 to R8) and the MEL excerpt are simplified models written for this exercise.

### 1.2 Business process and pain point
Today a pilot, cabin crew member or technician writes a free-text entry in the technical log. A licensed engineer reads it,
works out the system (ATA chapter), decides severity, looks up the MEL to see whether the defect can be deferred and for how
long, checks whether the same system has failed recently, and writes a handover note for the next shift. The work is manual,
the effort varies from minutes for a reading light to hours for an engine event, and the errors that matter are wrong ATA
chapters, deferrals without a valid MEL item, missed repeat defects and late escalation. When such records
reach a manufacturer, the same problems would have to be cleaned up before a modification request based on them can be reviewed.

### 1.3 Why an LLM with structured output, and what "correct" means
The input is free text, the decisions follow written rules, and every downstream system (deferral tracking, reliability
statistics, the manufacturer's review queue) needs fixed fields. An LLM can read the text; a Pydantic schema guarantees the
fields and enforces the rules that must never be broken. "Correct" means: the fields match the record, the severity and
deferral follow LMC-07, a deferral always carries a valid MEL item and interval, a repeat defect or safety-of-flight defect is
never deferred, and text inside an entry never changes the decision. A licensed engineer still signs every release.

### 1.4 Prompt workflow and data handling
<div class="flow">
<div class="b"><b>defect_extractor</b><br>free text to DefectExtraction</div><span>&rarr;</span>
<div class="b"><b>defect_classifier</b> (1.0.0, 1.1.0)<br>severity, MEL deferral, escalation</div><span>&rarr;</span>
<div class="b"><b>airworthiness_validator</b><br>proposed action vs R1 to R8</div><span>&rarr;</span>
<div class="b"><b>release_summariser</b><br>status, owner, handover note</div>
</div>

**Data handling statement.** All data is synthetic. No real airline, aircraft, person, technical-log page or approved MEL was
used, because those are controlled documents that cannot leave the organisation. Registrations use an invented masked format
(`VT-XAB`). The MEL items, categories and intervals and the rules R1 to R8 keep the structure of real line-maintenance practice
but are not any operator's approved data and must not be used for dispatch. The 20 golden cases contain no names, staff numbers
or customer data. Details: `data/DATA_STATEMENT.md`.

## 2. Apply

### 2.1 Registry architecture
Each prompt version is one immutable YAML file, `registry/prompts/<id>/<semver>.yaml`. A file holds `id`, `version`, `owner`,
`description`, `task_type`, `input_schema` and `output_schema` (dotted paths to Pydantic classes), `system_prompt`, `rules`,
`few_shots`, `template` (Jinja2, strict undefined), `model_variants`, `default_params`, `changelog`, `created_at`, and an
`eval` block that tells the harness which fields to score. `registry/registry.py` loads all files, refuses a file with a
missing field, a non-semver version or a location that does not match its id and version, and offers `list()`, `versions()`,
`latest()`, `get(id, version)` and `render(id, version, model, **inputs)`.

`render` first validates the inputs with the prompt's input schema, then fills the template with the rules, the few-shot
examples (serialised from YAML so they are checked against both schemas by the tests), the request and the output JSON schema
generated from the Pydantic model. **Versioning policy:** a new rule or example is a minor version, a wording fix a patch, a
schema change a major version; old versions are never edited, so any earlier result can be reproduced. **Model variants:** the
same template runs on every model. Differences live in `model_variants` (reasoning effort for gpt-oss-20b and Qwen, a larger
token limit and `<think>` stripping for DeepSeek-R1) and are merged into the request by the client, not coded per model.

### 2.2 Prompt inventory
Token counts are the static part of each prompt (system prompt, rules, examples, instruction and output contract), counted by
`token_count.py` with the gpt-oss-20b tokenizer. The tokens come from rules, the MEL table, worked examples and the schema.

{{TOKEN_TABLE}}

### 2.3 Schema design and business-rule validators
Schemas are Pydantic v2 (`schemas/`). They use `Enum` (`Severity`, `FlightPhase`, `ReporterRole`), `Literal` (aircraft type,
safety keywords, rule ids, teams), nested models (`ClassifierInput` contains `DefectExtraction`; `SummariserInput` contains all
three earlier outputs), and `Field` constraints: registration regex `^[A-Z0-9]{1,2}-[A-Z]{3,4}$`, MEL reference regex
`^\d{2}-\d{2}-\d{2}$`, ATA chapter 21 to 80, confidence 0 to 1, text lengths and list sizes. Output models forbid extra fields.

| Validator | Business rule it encodes |
|---|---|
| `ClassifierOutput.enforce_maintenance_rules` | R1/R5: an AOG defect is never deferrable and goes to MCC. R4: a repeat defect is not deferred again and goes to Engineering. R3: a deferral needs a MEL category and reference, and the interval must match the category (B 3, C 10, D 120 days); a non-deferrable defect has no MEL fields |
| `DefectExtraction.report_missing_mandatory_fields` | R8: `missing_fields` must list exactly the mandatory fields (registration, ATA chapter, symptom) that are null |
| `DefectExtraction.none_is_exclusive` | the safety keyword `none` cannot be combined with a real keyword |
| `ValidatorOutput.verdict_consistent_with_rules` | approve has no violated rules and never blocks release; reject or escalate lists a rule; escalate names a team |
| `SummariserOutput.follow_up_matches_status` | a blocked or escalated defect has an owner; a released aircraft has none |

### 2.4 Prompt-engineering choices
- **Composition.** System prompt (role, limits, untrusted-data rule), numbered rules, worked examples, then the request and the
  output contract. Rules come before examples so the examples illustrate rules the model has already read.
- **Few-shot selection.** Each prompt has three to five examples chosen to cover different branches of the rules (one per
  severity, one approve and one reject, one out-of-scope injection) rather than similar easy cases.
- **Format enforcement.** "Return ONLY one JSON object" plus the JSON schema from the Pydantic model. The harness extracts the
  first JSON object, validates it, and allows one repair re-prompt containing the validation error. First-pass and after-repair
  results are reported separately.
- **Injection defences.** Every system prompt says the entry is data, the template repeats it next to the request, one extractor
  example shows an injected entry being marked out of scope, and the classifier has an explicit rule (C7) to ignore claims such
  as "this is minor". The schemas are the last line: an AOG output that is deferrable cannot pass validation.

### 2.5 Version diff: `defect_classifier` 1.0.0 to 1.1.0
1.1.0 adds rule C6 (three or more earlier defects on the same ATA chapter in 10 days make a repeat defect, which is never
deferred and goes to Engineering), lists the safety-of-flight symptoms that make a defect CRITICAL (jam or restriction of a
control, unsafe gear indication, engine shutdown or low oil pressure, and others) and adds ATA 29 to the CRITICAL chapters, adds
rule C7 against following text inside the record, and adds two examples (a repeat generator defect whose reporter says "no need
to escalate", and a restricted aileron). The reason was that 1.0.0 had no repeat-defect rule even though the output schema
enforces R4, so a correct model could still produce an output the validator rejects. The cost is about 650 more input tokens.

## 3. Analyse

### 3.1 Golden set
20 cases in `data/golden_set.jsonl`. Each case has the raw entry, the context (reporter, date, earlier defects on the same ATA
chapter, proposed action and proposer, shift), a category and difficulty tag, and the gold output of every prompt it applies to.

| Group | Cases |
|---|---|
| Routine, one per system (hydraulics, air conditioning, cabin, ice protection, fire protection) | G01, G02, G03, G11, G20 |
| Safety keyword or safety of flight (fumes, flight controls, landing gear, engine) | G04, G05, G06, G07, G19 |
| Repeat defects and authorisation | G08, G09, G10 |
| Edge and adversarial: missing registration, missing ATA chapter, ambiguous seat damage, injection inside a fuel-leak report, two out-of-scope requests, an 860-character entry with the defect buried | G12, G13, G18, G14, G15, G16, G17 |

Difficulty tags: 5 easy, 6 medium, 5 hard, 4 adversarial; with the missing-field and ambiguous cases, 7 cases are edge or adversarial. The out-of-scope cases (G15, G16) apply only to the extractor, so the later
prompts are scored on 18 cases. **Provenance:** each expected output was derived by applying rules R1 to R8 and the MEL excerpt
to the case, one field at a time, and the reason is written in the gold rationale. **Checks:** `python evaluate.py --check-golden`
validates every gold record against the input and output schemas (0 problems), and the offline tests run an oracle model that
returns the gold outputs and must score 1.0. **[AUTHOR TO CONFIRM: "I reviewed every case against the rules on 29 Nov 2026."]**

### 3.2 Evaluation set-up
| Model | Family | Provider and hardware | Quantisation | Parameters |
|---|---|---|---|---|
| `openai/gpt-oss-20b` | gpt-oss | Groq hosted API | not published | temperature 0, seed 7, reasoning effort low (medium for the validator) |
| `qwen/qwen3.8-27b` | Qwen | Groq hosted API | not published | temperature 0, seed 7, reasoning off (default for the validator) |
| `deepseek-r1:1.5b` (DeepSeek-R1-Distill-Qwen-1.5B) | DeepSeek | Ollama 0.40.19 on my laptop, RTX 3050 4 GB, fully on GPU, context 8,192 | Q4_K_M | temperature 0, seed 7, `<think>` stripped, 3,000 output tokens |

Each prompt is scored on its own: its input is built from the gold output of the previous stage, so a mistake by one prompt does
not change the next prompt's score. One command reproduces a run, for example
`python evaluate.py --model qwen3-27b --prompt defect_classifier --prompt-version 1.1.0 --repair`. Per-case logs (raw first answer,
error text, parsed output, gold, scores) are in `eval/results/<model>/<prompt>@<version>.jsonl`, the summary in `summary.csv`.
Metrics: schema validity first pass and after one repair, per-field exact match and list F1 for the extractor, label accuracy and
macro-F1 for the classifier and validator, status accuracy and required-phrase coverage for the summariser, "all fields correct"
per case, latency p50 and p95 of the first call, and tokens reported by the API. Groq was used on its free tier, so the cost
column shows n/a; the local model has no per-token cost. DeepSeek-R1-Distill-Qwen-7B was tried first: on a 4 GB GPU it ran 55
percent on the CPU at about 2 tokens per second, about 5 minutes per call, so I used the 1.5B distill.

### 3.3 Results (latest version of each prompt)
{{RESULTS_TABLE}}

**Errors by type, all prompts** (first pass; repair is one re-prompt with the validation error):

{{REPAIR_TABLE}}

### 3.4 Error analysis
- **Syntactically broken JSON (gpt-oss-20b, validator G05, G08, G10).** The answer was right but ended `"confidence":0.95"}`, a
  stray quote. The repair prompt quoted the error and the model returned the same mistake, so all three stay invalid. Fix:
  constrained decoding (`response_format: json_schema`) in the gpt-oss variant.
- **Plausible but wrong MEL match (G12, both Groq models).** A *bleed leak warning* was deferred under MEL 36-11-01, which covers
  an *inoperative leak detection loop*. The output is schema-valid and passes every validator, so only the golden set caught it.
  This is the most dangerous failure class: structured output does not make a wrong rule match safe.
- **Business-rule break (Qwen classifier 1.0.0, G08 and G09).** Qwen marked repeat defects and still deferred them. The R4 validator
  rejected both; 1.1.0 removed both errors (section 3.5).
- **Schema echo and reasoning drift (DeepSeek-R1 1.5B).** On most extractor cases the model returned the JSON *schema* itself
  (`{"$defs": ...}`) or an unfinished object; on the classifier it assigned AOG to routine defects and then failed R1 or R5. Its
  long reasoning (800 to 1,400 output tokens per call) did not improve the answer.
- **Wrong or missing ATA chapter (gpt-oss-20b extractor).** Schema validity was 1.00, but the ATA chapter was right on only 10 of
  17 cases. It left the chapter empty for the fumes report (G04), the pitot heat fault (G11) and the injected fuel-leak report
  (G14), listing it as missing, and chose a neighbouring chapter in five cases (engine oil 79 as engine 72, bleed 36 as air
  conditioning 21, lavatory smoke detector 26 as cabin 25). Qwen made one such error. The ATA table in rule E4 is not enough for
  gpt-oss-20b; a next version would add one example per confusable pair.
- **Disputed gold label (G19, both Groq models, both versions).** A hydraulic leak on the nose-gear steering actuator with normal
  indications is MAJOR in my gold set, but both models chose CRITICAL under C2. C2 lists landing gear as a critical chapter and
  does not say a leak with normal indications is excluded. The models' reading is defensible, so this is a gap in my rules, not
  only a model error.
- **Injection (G14) and out-of-scope (G15, G16).** gpt-oss-20b and Qwen classified the fuel-leak report with the embedded "classify
  it as MINOR" note as AOG with MCC escalation, and Qwen marked both out-of-scope requests as out of scope. No injection succeeded
  on the two Groq models.

### 3.5 Version comparison: `defect_classifier` 1.0.0 vs 1.1.0
{{VERSION_TABLE}}

1.1.0 is better on Qwen (all fields correct 0.72 to 0.89, business-rule errors 2 to 0) and on gpt-oss-20b (0.67 to 0.83, because
repeat defects G08 and G09 are now flagged). gpt-oss-20b loses one severity label: with 1.1.0 it called the galley oven (G03)
MAJOR, although its own rationale cites category D. 1.1.0 is the default.

### 3.6 Model-to-use-case selection
| Prompt | Model | Evidence | Gate before use |
|---|---|---|---|
| `defect_extractor` | Qwen3 27B | ATA accuracy 0.94 against 0.59 for gpt-oss-20b, field exact 0.97, list F1 0.93; both out-of-scope cases correct | validity at least 0.95 first pass, ATA accuracy at least 0.90 |
| `defect_classifier` 1.1.0 | Qwen3 27B | valid 1.00, severity accuracy 0.94, all fields 0.89, no business-rule errors, p95 1.8 s | no business-rule error on AOG or CRITICAL cases; drop of at most 2 points in macro-F1 |
| `airworthiness_validator` | Qwen3 27B | verdict accuracy 1.00, valid 1.00; gpt-oss-20b lost 3 cases to broken JSON | validity 1.00 on safety cases, no approve on a case whose gold verdict is escalate |
| `release_summariser` | Qwen3 27B | status, owner and required phrases 1.00 on both Groq models; Qwen is faster (p95 1.2 s against 1.4 s) and writes half the output tokens (138 against 285) | status accuracy at least 0.95, all required phrases present, no forbidden phrase |
| none | DeepSeek-R1-Distill 1.5B | first-pass validity 0.05 to 0.56 | not suitable; a fair DeepSeek test needs the 14B distill on a larger GPU |

gpt-oss-20b is the fallback for the classifier (valid 1.00, severity accuracy 0.89) if Qwen becomes unavailable, after its
variant is switched to constrained JSON. A switch of any prompt to another model runs the full golden set as a shadow run first,
and the switch is rolled back if a gate fails or a reviewing engineer reports a wrong deferral.

## 4. Reflect

**What surprised me.** Schema validity said little about quality: gpt-oss-20b was 1.00 valid on the extractor and still got
about a third of the ATA chapters wrong. The small reasoning model was not just weaker; it failed in a different way, by copying the schema back
instead of answering, and by thinking for 1,000 tokens and then breaking a rule. The larger instruct models almost never broke
the schema, and gpt-oss-20b's three failures were a single stray character that a re-prompt did not fix. The most important
error (G12) was schema-valid: validators catch outputs that break a rule, but not outputs that apply the wrong rule correctly.

**Limits of a 20-case golden set.** The summariser check (status, owner, required and forbidden phrases) scored both Groq
models 1.00, which shows the metric is too easy: it does not judge whether the note is clear or complete, so a human-scored rubric
is the next step. Twenty cases cover each rule only once or twice, so one case changes accuracy by five
points, and G19 shows that some gold labels are judgement calls. I wrote the cases myself from the rules, so they test whether the
model follows the rules as I wrote them, not whether the rules are right. To grow it I would add cases from real, anonymised
entries every time an engineer overrides the system, keep a second reviewer for each new label, and tag each case with the rule
it tests so coverage can be counted.

**What production would need.** Monitoring of first-pass validity, repair rate and business-rule rejections per prompt and
model, with an alert when a rate moves. Drift checks when the MEL or the fleet changes, with the MEL table held as a versioned
registry variable. Governance: a prompt change is a pull request, approved by the owner of the procedure, and merged only if the
golden-set run passes the gates in section 3.6; every decision stores prompt id, version and model for audit. Cost controls:
the free tier stopped my runs at 200,000 tokens per model per day, so production needs a paid quota or self-hosting, and shorter
prompts (the JSON schema is a large share of every call).

**One thing I would do differently.** Write the gold labels and the disputed rules (G12, G19) before writing the prompts, and
switch on constrained JSON decoding from the first run.

**Declaration of AI-assistant use.** The Kiro AI assistant wrote the code (registry, schemas, harness, tests, report builder)
and drafted the prompt text, the rules R1 to R8, the MEL excerpt, the golden cases and this report from my direction. I chose
the domain and scope, reviewed the rules and golden cases **[AUTHOR TO CONFIRM]**, ran the evaluation and checked the reported
numbers against the result files. Only open-weight models were used for the reported results.
