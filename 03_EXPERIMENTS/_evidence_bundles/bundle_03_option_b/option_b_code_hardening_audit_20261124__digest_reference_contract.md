# Seed-101 Draw-Digest Reference Contract

## Schema

File: `<digest_store_dir>/seed101_draw_digest_reference.json`

```json
{
  "schema": "option_b_seed101_digest_reference_v1",
  "complete": true,
  "immutable": true,
  "seed": 101,
  "created_by_arm": "M0",
  "run_identity": "M0_101",
  "n_epochs": 12,
  "digests_by_epoch": {
    "0": "<64-hex>",
    "...": "...",
    "11": "<64-hex>"
  },
  "meta": { "created_by_arm": "M0", "seed": 101, "run_identity": "M0_101", "n_patients": <int> }
}
```

Validation (`validate_digest_reference_payload`) requires all of the above identity fields, `complete=true`, `immutable=true`, exact epoch set `{0..11}`, and 64-char hex digests. Valid JSON alone is insufficient.

## Ownership rule

| Arm / seed | May create reference? | May read/compare? |
|------------|----------------------|-------------------|
| M0 / 101   | Yes (once)           | N/A (creator)     |
| A / 101    | **No**               | Yes (required)    |
| B / 101    | **No**               | Yes (required)    |
| C / 101    | **No**               | Yes (required)    |
| M0 / 202   | **No** (excluded)    | **No** (excluded) |
| Other arm+seed combos | Rejected fail-closed | Rejected |

Both **arm** and **seed** are enforced. Wrong arm with seed 101, or wrong seed for the seed-101 protocol, fails closed.

## Lifecycle

1. **M0-101 creation**: `ensure_seed101_digests` builds the full 12-epoch digest map in memory (`matched_seed101_digest_table` — unchanged sampler/digest algorithm), then `write_digest_reference_atomic` publishes one complete artifact via `os.open(..., O_CREAT|O_EXCL|O_WRONLY)`.
2. **No partial publish**: Incomplete epoch maps never reach disk as a “complete” reference. Consumers reject `complete=false` / missing epochs / extra epochs.
3. **Immutability**: Second M0-101 create hits `FileExistsError` → `PilotSafetyError`. No unconditional replace/refresh.
4. **Consumers**: `assert_consumer_seed101_reference_ready` validates existing complete reference **before** dataset/checkpoint/CUDA factories. Later `load_and_compare_digest_reference` compares every epoch digest.
5. **Interruption**: If M0-101 dies before the atomic write, no reference file exists → A/B/C fail closed on missing file. If write fails mid-stream, the target is unlinked when possible; a corrupt partial file fails schema validation.

## Atomicity / races

- First creator wins with exclusive create.
- Concurrent/simulated colliding creators cannot overwrite; loser fails with a clear error (`seed-101 digest reference already exists`).
- Best-effort `chmod(0o444)` after write (platform-dependent); protocol safety does not depend on chmod alone.

## Failure behaviour (consumers)

Missing file, malformed JSON, wrong schema/version, wrong arm/seed/run_identity, `complete≠true`, incomplete/extra/duplicate epoch keys, non-hex digests, or any per-epoch mismatch → `PilotSafetyError`.

## M0-202 exclusion

Seed 202 with arm M0 returns deterministic digests for logging only and does not touch `seed101_draw_digest_reference.json`. Non-M0 with seed 202 is rejected.
