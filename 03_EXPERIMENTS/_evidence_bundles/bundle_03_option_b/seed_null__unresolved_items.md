# Unresolved items

## Blocked stages
- **Stage 2 bias-shift null:** BLOCKED_NO_SAVED_PREDICTIONS
- **Stage 3 precision–recall / matched-FP:** BLOCKED_NO_SAVED_PREDICTIONS

## Missing inputs
- Native-volume validation prediction arrays for M0-101, M0-202, A-101, B-101
- Only `prediction_sha256` hashes were retained by the completed Protocol A pipeline

## Not authorised to resolve
- Regenerating predictions via new inference (explicitly forbidden by this task)
- Accessing test/holdout data
- Changing G5 / protocol / checkpoints

## Still open scientifically
- Whether B-101's operating point is largely a global HU shift of M0-101
- Whether B retains recall advantage at matched false-positive fraction
- These require saved (or separately authorised) validation predictions
