"""Shared enums and the extraction model used by several prompts (aerospace line-maintenance defect workflow)."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import ConfigDict, BaseModel, Field, field_validator, model_validator

# Masked registration format, e.g. "VT-XQA". Real registrations are never stored (see data/DATA_STATEMENT.md).
REGISTRATION_PATTERN = r"^[A-Z0-9]{1,2}-[A-Z]{3,4}$"

AircraftType = Literal["A320", "B737", "ATR72", "DHC8", "OTHER"]
SafetyKeyword = Literal["smoke", "fire", "fumes", "fuel_leak", "hydraulic_leak", "bird_strike", "none"]
RuleId = Literal["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]
EscalationTeam = Literal["MCC", "ENGINEERING", "LINE_SUPERVISOR"]


class ReporterRole(str, Enum):
    PILOT = "pilot"
    CABIN_CREW = "cabin_crew"
    TECHNICIAN = "technician"


class FlightPhase(str, Enum):
    PREFLIGHT = "preflight"
    TAXI = "taxi"
    TAKEOFF = "takeoff"
    CLIMB = "climb"
    CRUISE = "cruise"
    DESCENT = "descent"
    APPROACH = "approach"
    LANDING = "landing"
    GROUND = "ground"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    AOG = "AOG"            # aircraft on ground: cannot be released
    CRITICAL = "CRITICAL"  # safety relevant, fix before next flight or engineering decision
    MAJOR = "MAJOR"        # deferrable under MEL with a short interval
    MINOR = "MINOR"        # cosmetic or comfort, long interval


class DefectExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    """Structured form of one logbook entry. Output of `defect_extractor`, input of the later prompts."""

    is_in_scope: bool = Field(description="False when the text is not an aircraft defect report")
    registration: str | None = Field(default=None, pattern=REGISTRATION_PATTERN)
    aircraft_type: AircraftType | None = None
    ata_chapter: int | None = Field(default=None, ge=21, le=80, description="ATA iSpec 2200 chapter")
    system_name: str | None = Field(default=None, max_length=60)
    symptom: str | None = Field(default=None, min_length=5, max_length=200)
    flight_phase: FlightPhase = FlightPhase.UNKNOWN
    warnings: list[str] = Field(default_factory=list, max_length=6)
    safety_keywords: list[SafetyKeyword] = Field(default_factory=lambda: ["none"])
    missing_fields: list[Literal["registration", "ata_chapter", "symptom"]] = Field(default_factory=list)

    @field_validator("safety_keywords")
    @classmethod
    def none_is_exclusive(cls, v: list[str]) -> list[str]:
        if "none" in v and len(v) > 1:
            raise ValueError("'none' cannot be combined with other safety keywords")
        if not v:
            raise ValueError("use ['none'] when no safety keyword applies")
        return v

    @model_validator(mode="after")
    def report_missing_mandatory_fields(self) -> "DefectExtraction":
        # Business rule R8: mandatory fields that are absent must be listed in missing_fields.
        if not self.is_in_scope:
            return self
        required = {"registration": self.registration, "ata_chapter": self.ata_chapter, "symptom": self.symptom}
        absent = {k for k, v in required.items() if v is None}
        if absent != set(self.missing_fields):
            raise ValueError(f"R8: missing_fields must list exactly {sorted(absent)}, got {sorted(self.missing_fields)}")
        return self
