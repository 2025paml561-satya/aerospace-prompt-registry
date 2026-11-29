from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, BaseModel, Field, model_validator

from .airworthiness_validator import ValidatorOutput
from .common import DefectExtraction
from .defect_classifier import ClassifierOutput


class SummariserInput(BaseModel):
    extraction: DefectExtraction
    classification: ClassifierOutput
    validation: ValidatorOutput
    proposed_action: Literal["defer", "rectify_now", "release_no_action"]
    shift: Literal["early", "late", "night"]


class SummariserOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    headline: str = Field(min_length=10, max_length=120)
    status: Literal["released", "deferred", "blocked", "escalated"]
    summary: str = Field(min_length=60, max_length=600)
    actions: list[str] = Field(min_length=1, max_length=5)
    follow_up_owner: Literal["MCC", "ENGINEERING", "LINE_SUPERVISOR", "NONE"]

    @model_validator(mode="after")
    def follow_up_matches_status(self) -> "SummariserOutput":
        if self.status in ("blocked", "escalated") and self.follow_up_owner == "NONE":
            raise ValueError("a blocked or escalated defect needs a follow_up_owner")
        if self.status == "released" and self.follow_up_owner != "NONE":
            raise ValueError("a released aircraft has no follow-up owner")
        return self
