# Option B Config Resolution Contract

## Loader

Canonical loader: `synthrad_sct.config.load_config`.

Semantics (established project convention; no second YAML system):

1. Load YAML; root must be a mapping (non-dict rejected).
2. If `_base` present, resolve recursively relative to the config file directory.
3. Deep-merge parent into child (`_deep_merge`: nested dicts merge; other values replace).
4. Cycle detection via resolved-path stack → `ValueError`.
5. Missing base file → `FileNotFoundError`.
6. Optional `local.yaml` overlay in the same directory (later wins; `_base` stripped from local).
7. Optional `SYNTHRAD_DATASET_ROOT` env sets `dataset.root`.

## Pilot canonical entry

`resolve_option_b_pilot_config(config_path, cli_overrides=None)`:

1. `load_config(path)` — full `_base` chain.
2. `apply_cli_overrides(cfg, overrides)` — documented path overrides.
3. `validate_pilot_config(cfg)` — frozen Option B decisions.
4. Returns `ResolvedPilotConfig` (`cfg`, `info`, `config_path`, `config_sha256`, `summary`).

Used by **both**:

- `--dry-validate-config`
- authorised training path (`main` → `_run_authorised` after the auth gate)

There is no separate shallow merge later in the call chain.

## Override precedence (later wins)

1. `_base` inheritance chain (deep-merge)
2. Optional `configs/.../local.yaml` (if present)
3. `SYNTHRAD_DATASET_ROOT`
4. CLI overrides via `apply_cli_overrides`: `split`, `index`, `manifest`, `init_generator`, `output_root`, `digest_store_dir`, `c_gate_artifact`

## Dry-validation / production parity

- Same resolver and same validation functions.
- Dry-validate prints `RESOLVED_SUMMARY` JSON and exits before factories.
- Dry-validate does **not** walk dataset/cache/checkpoint directories; path strings may be validated as strings only.
- C-101: dry-validate checks gate-artifact **contract** (path required; if provided, structural `validate_c_gate_artifact`). Gate presence is **not** training authorisation. Auth env remains required for launch.

## Validation rules (frozen; not revised here)

- Arm ∈ {M0, A, B, C}; seed matches run identity (101 / 202 for M0-202).
- Epochs = 12; scheduler `none`; early stopping off; constant LR design.
- Checkpoint epochs `[4, 8, 12]`; primary epoch 12.
- Loss coefficients per arm (α/β freeze); L1=100, SSIM=50; dense bone L1 off.
- Dataset split restrictions reject test-like usage at the config/safety layer.
- Run-directory uniqueness enforced at authorised run time (`require_unique_run_dir`), not during dry-validate filesystem walks.
- C requires gate flag / artifact contract without treating it as auth.

## Shipped arm configs

`configs/occupancy_intensity_pilot/`:

- `_base_option_b.yaml` → nested into native-patch base chain
- `M0_101.yaml`, `M0_202.yaml`, `A_101.yaml`, `B_101.yaml`, `C_101.yaml`
