"""File-based prompt registry.

Layout: registry/prompts/<prompt_id>/<semver>.yaml. One file is one immutable version of one prompt.

    reg = Registry()
    reg.list()
    spec = reg.get("defect_classifier", version="1.1.0", model="qwen3-27b")
    rendered = reg.render("defect_classifier", model="qwen3-27b", **inputs)   # inputs validated by the input schema
"""
from __future__ import annotations

import importlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
REQUIRED_FIELDS = (
    "id", "version", "owner", "description", "task_type", "input_schema", "output_schema", "system_prompt",
    "rules", "few_shots", "template", "model_variants", "default_params", "changelog", "created_at",
)
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


class RegistryError(Exception):
    pass


def _semver_key(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))


@dataclass
class PromptSpec:
    data: dict[str, Any]
    path: Path

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    @property
    def id(self) -> str:
        return self.data["id"]

    @property
    def version(self) -> str:
        return self.data["version"]

    def _load(self, dotted: str) -> type[BaseModel]:
        module, _, name = dotted.rpartition(".")
        return getattr(importlib.import_module(module), name)

    @property
    def input_model(self) -> type[BaseModel]:
        return self._load(self.data["input_schema"])

    @property
    def output_model(self) -> type[BaseModel]:
        return self._load(self.data["output_schema"])


@dataclass
class RenderedPrompt:
    prompt_id: str
    version: str
    model: str | None
    messages: list[dict[str, str]]
    params: dict[str, Any]
    variant: dict[str, Any] = field(default_factory=dict)
    output_model: type[BaseModel] | None = None


class Registry:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else ROOT / "prompts"
        self._specs: dict[str, dict[str, PromptSpec]] = {}
        self._env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=False)
        self.reload()

    # ---- loading -------------------------------------------------------------------------------------------------
    def reload(self) -> None:
        self._specs = {}
        for path in sorted(self.root.glob("*/*.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            missing = [k for k in REQUIRED_FIELDS if k not in data]
            if missing:
                raise RegistryError(f"{path}: missing fields {missing}")
            if not SEMVER.match(str(data["version"])):
                raise RegistryError(f"{path}: version {data['version']!r} is not semver")
            data["version"] = str(data["version"])
            if path.stem != data["version"] or path.parent.name != data["id"]:
                raise RegistryError(f"{path}: file location must be <id>/<version>.yaml")
            self._specs.setdefault(data["id"], {})[data["version"]] = PromptSpec(data, path)

    # ---- query ---------------------------------------------------------------------------------------------------
    def list(self) -> list[tuple[str, list[str]]]:
        return [(pid, sorted(vs, key=_semver_key)) for pid, vs in sorted(self._specs.items())]

    def versions(self, prompt_id: str) -> list[str]:
        if prompt_id not in self._specs:
            raise RegistryError(f"unknown prompt id {prompt_id!r}")
        return sorted(self._specs[prompt_id], key=_semver_key)

    def latest(self, prompt_id: str) -> str:
        return self.versions(prompt_id)[-1]

    def get(self, prompt_id: str, version: str | None = None, model: str | None = None) -> PromptSpec:
        version = version or self.latest(prompt_id)
        try:
            return self._specs[prompt_id][version]
        except KeyError:
            raise RegistryError(f"no prompt {prompt_id!r} version {version!r}; have {self.versions(prompt_id)}") from None

    def variant(self, spec: PromptSpec, model: str | None) -> dict[str, Any]:
        variants = spec["model_variants"] or {}
        return dict(variants.get(model, {})) if model else {}

    # ---- rendering -----------------------------------------------------------------------------------------------
    @staticmethod
    def output_json_schema(spec: PromptSpec) -> str:
        return json.dumps(spec.output_model.model_json_schema(), separators=(",", ":"))

    def context(self, spec: PromptSpec, input_json: str) -> dict[str, Any]:
        shots = [{"input": json.dumps(s["input"], separators=(",", ":")),
                  "output": json.dumps(s["output"], separators=(",", ":"))} for s in spec["few_shots"]]
        return {
            "rules": spec["rules"].strip(),
            "few_shots": shots,
            "input_json": input_json,
            "output_json_schema": self.output_json_schema(spec),
        }

    def render(self, prompt_id: str, version: str | None = None, model: str | None = None, **inputs: Any) -> RenderedPrompt:
        spec = self.get(prompt_id, version)
        validated = spec.input_model.model_validate(inputs)  # input schema enforced before any model call
        user = self._env.from_string(spec["template"]).render(**self.context(spec, validated.model_dump_json()))
        variant = self.variant(spec, model)
        params = {**spec["default_params"], **{k: v for k, v in variant.items() if k in ("temperature", "max_tokens")}}
        system = spec["system_prompt"].strip()
        return RenderedPrompt(spec.id, spec.version, model,
                              [{"role": "system", "content": system}, {"role": "user", "content": user}],
                              params, variant, spec.output_model)

    def static_text(self, spec: PromptSpec) -> str:
        """Everything in the prompt that does not depend on the request: used for the token count."""
        ctx = self.context(spec, "")
        return spec["system_prompt"].strip() + "\n" + self._env.from_string(spec["template"]).render(**ctx)
