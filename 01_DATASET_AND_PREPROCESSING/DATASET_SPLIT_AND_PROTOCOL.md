# Dataset split and protocol

**Frozen seed-42 patient-level split** (centres A/C research cohort):

| Split | n patients |
|-------|------------|
| Train | 110 |
| Validation | 24 |
| Test | 22 |

Stratification by centre is documented in project data protocol materials.  
**Reuse caveat:** validation has been used repeatedly for model selection and gates; treat late comparisons as **exploratory internal validation** where labelled as such in source reports.  
**Test caveat:** historically accessed for internal Protocol A / post-hoc work — not a pristine holdout for those analyses.
