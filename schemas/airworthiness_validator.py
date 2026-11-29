from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, BaseModel, Field, model_validator

from .common import DefectExtraction, EscalationTeam, RuleId
from .defect_classifier import ClassifierOutput


class ValidatorInput(BaseModel):
    extraction: DefectExtraction
    classification: ClassifierOutput
    proposed_action: Literal["defer", "rectify_now", "release_no_action"]
    proposed_by: Literal["line_engineer", "technician", "planner"]


class ValidatorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["approve", "reject", "escalate"]
    violated_rules: list[RuleId] = Field(default_factory=list, max_length=8)
    release_blocked: bool
    escalation_team: EscalationTeam | None = None
    reasons: list[str] = Field(min_length=1, max_length=5)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def verdict_consistent_with_rules(self) -> "ValidatorOutput":
        if self.verdict == "approve" and self.violated_rules:
            raise ValueError("an approved action cannot list violated rules")
        if self.verdict != "approve" and not self.violated_rules:
            raise ValueError("a rejected or escalated action must list at least one violated rule")
        if self.verdict == "escalate" and self.escalation_team is None:
            raise ValueError("R5: an escalated action must name an escalation_team")
        if self.verdict == "approve" and self.release_blocked:
            raise ValueError("an approved action cannot block release")
        if len(set(self.violated_rules)) != len(self.violated_rules):
            raise ValueError("violated_rules must not repeat a rule")
        return self
