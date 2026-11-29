# Data handling statement

**Domain:** line maintenance of a regional airline (defect reports from pilots, cabin crew and technicians).

**All data in this repository is synthetic.** No real airline, aircraft, person, tech-log page or MEL document was used.
- Registrations are invented in a masked format (`VT-XAB`). They do not belong to real aircraft.
- The Minimum Equipment List excerpt in the prompts, the item numbers (for example `21-51-01`), the categories and the
  intervals are a simplified exercise version. They are not any operator's approved MEL and must not be used for real
  dispatch decisions.
- The rules R1 to R8 and the procedure name LMC-07 are a simplified model of line-maintenance practice written for
  this exercise. They keep the real structure (safety keywords, safety-critical ATA chapters, MEL deferral categories
  A to D, repeat-defect review, authorisation, complete records) but are not a real procedure.
- The golden set (`golden_set.jsonl`) contains 20 hand-written entries. No names, phone numbers, employee numbers or
  customer data appear in it.

**Why synthetic:** real tech logs and approved MELs are controlled documents of the operator and cannot leave the
organisation.

**Ground truth:** see the "Golden set" section of the README.
