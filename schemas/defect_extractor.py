from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from .common import DefectExtraction, ReporterRole


class ExtractorInput(BaseModel):
    entry_id: str = Field(pattern=r"^E\d{3}$")
    raw_text: str = Field(min_length=10, max_length=2000, description="Free-text logbook or tech-log entry")
    reported_by: ReporterRole
    reported_date: date


ExtractorOutput = DefectExtraction
