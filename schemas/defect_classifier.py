from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import ConfigDict, BaseModel, Field, model_validator

from .common import DefectExtraction, EscalationTeam, Severity

# Rectification interval in calendar days by MEL category (rule R3). Category A is set by the MEL item remarks.
CATEGORY_DAYS = {"B": 3, "C": 10, "D": 120}
SAFETY_KEYWORDS_AOG = {"smoke", "fire", "fumes", "fuel_leak"}


class ClassifierInput(BaseModel):
    extraction: DefectExtraction
    discovery_date: date
    prior_defects_same_ata_10d: int = Field(ge=0, le=20, description="Earlier defects on the same aircraft and ATA chapter in the last 10 days")


class ClassifierOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Severity
    deferrable: bool
    mel_category: Literal["A", "B", "C", "D"] | None = None
    mel_reference: str | None = Field(default=None, pattern=r"^\d{2}-\d{2}-\d{2}$")
    rectify_by_days: int | None = Field(default=None, ge=1, le=120)
    repeat_defect: bool
    escalation_team: EscalationTeam | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=20, max_length=400)

    @model_validator(mode="after")
    def enforce_maintenance_rules(self) -> "ClassifierOutput":
        # R1/R5: an AOG aircraft cannot be deferred and must be escalated to Maintenance Control.
        if self.severity == Severity.AOG:
            if self.deferrable:
                raise ValueError("R1: an AOG defect cannot be deferrable")
            if self.escalation_team != "MCC":
                raise ValueError("R5: an AOG defect must be escalated to MCC")
        # R4: a repeat defect needs an Engineering review and cannot be deferred again.
        if self.repeat_defect:
            if self.deferrable:
                raise ValueError("R4: a repeat defect cannot be deferred again")
            if self.escalation_team != "ENGINEERING" and self.severity != Severity.AOG:
                raise ValueError("R4: a repeat defect must be escalated to ENGINEERING")
        # R3: a deferral must carry a MEL category, a MEL item reference and a matching interval.
        if self.deferrable:
            if self.mel_category is None or self.mel_reference is None:
                raise ValueError("R3: a deferral needs mel_category and mel_reference")
            expected = CATEGORY_DAYS.get(self.mel_category)
            if expected is not None and self.rectify_by_days != expected:
                raise ValueError(f"R3: category {self.mel_category} requires rectify_by_days={expected}")
            if self.mel_category == "A" and self.rectify_by_days is None:
                raise ValueError("R3: category A needs an explicit rectify_by_days")
        else:
            if self.mel_category or self.mel_reference or self.rectify_by_days:
                raise ValueError("R3: MEL fields must be empty when the defect is not deferrable")
        return self
