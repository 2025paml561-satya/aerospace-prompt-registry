# Part B declaration

<div class="sub" markdown="1">
PCAM ZG516 Applied Generative AI, Assignment 2, Part B (individual work, 8 marks)
</div>

| | |
|---|---|
| Name | Satya Prakash |
| Student ID | 2025paml561 |
| Use case | Versioned prompt registry for aircraft defect handling (simulated line-maintenance process) |
| Repository | https://github.com/2025paml561-satya/aerospace-prompt-registry |
| Report | `report.pdf` in the repository (6 pages, limit 8) |

## 1. Individual work
I confirm that Part B is my individual submission. I did not share my prompts, business rules or golden set with another
student, and I did not use another student's golden set.

## 2. Models
Only open-weight models were used for the reported results: `openai/gpt-oss-20b` and `qwen/qwen3.8-27b` (Groq hosted API) and
`deepseek-r1:1.5b`, DeepSeek-R1-Distill-Qwen-1.5B (Ollama on my laptop). No closed or proprietary model (GPT-4o, Claude, Gemini or
similar) was used to produce any reported result.

## 3. Data handling
All data in the repository is synthetic. No real airline, aircraft, person, technical-log page, approved MEL or confidential
document of my employer was used. Registrations are invented in a masked format. The rules R1 to R8 and the MEL excerpt are a
simplified model written for this exercise. No API key or other secret is stored in the repository.

## 4. Use of an AI assistant
The Kiro AI assistant was used throughout Part B. It wrote the code (prompt registry, Pydantic schemas, evaluation harness,
metrics, tests, token counter and report builder), and from my direction it drafted the prompt text, the business rules R1 to
R8, the MEL excerpt, the 20 golden cases and the report text. I chose the domain and scope, reviewed the rules and the golden
cases, decided which models to use, ran the evaluation, and checked the reported numbers against the result files in
`eval/results/`. Every number in the report comes from those files.

## 5. Reproducibility
The evaluation runs with one command from the repository README:
`python evaluate.py --model <model> --prompt <prompt id> --prompt-version <version> --repair`.

<br>

| | |
|---|---|
| Signature | |
| Date | |
