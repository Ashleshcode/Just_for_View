"""YAML configuration loading with optional ``_base`` inheritance."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path, *, _stack: list[Path] | None = None) -> dict[str, Any]:
    """Load a YAML config, resolving ``_base`` relative to the config file.

    Optional overlays (later wins):
    1. ``_base`` inheritance (recursive deep-merge; cycles rejected)
    2. ``configs/local.yaml`` if present (gitignored machine overlay)
    3. ``SYNTHRAD_DATASET_ROOT`` environment variable
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    resolved = path.resolve()
    stack = list(_stack or [])
    if resolved in stack:
        chain = " -> ".join(str(p) for p in stack + [resolved])
        raise ValueError(f"cyclic _base inheritance: {chain}")
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config root must be a mapping, got {type(cfg).__name__}: {path}")
    base_name = cfg.pop("_base", None)
    if base_name:
        parent = load_config(path.parent / base_name, _stack=stack + [resolved])
        cfg = _deep_merge(parent, cfg)

    # Optional machine-local overlay (never commit secrets/absolute-only configs).
    local_path = path.parent / "local.yaml"
    if local_path.is_file() and resolved != local_path.resolve():
        with local_path.open(encoding="utf-8") as handle:
            local_cfg = yaml.safe_load(handle) or {}
        if not isinstance(local_cfg, dict):
            raise ValueError(f"local.yaml root must be a mapping: {local_path}")
        local_cfg.pop("_base", None)
        cfg = _deep_merge(cfg, local_cfg)

    # Environment override for dataset root (preferred portable mechanism).
    env_root = os.environ.get("SYNTHRAD_DATASET_ROOT")
    if env_root:
        cfg.setdefault("dataset", {})["root"] = env_root
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)


def config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_adversarial_training(cfg: dict[str, Any]) -> bool:
    """Whether PatchGAN / adversarial training is enabled.

    Config field: ``training.adversarial_training`` (bool).

    - ``true`` (default when omitted): historical Pix2Pix — build and train D,
      include the adversarial generator term.
    - ``false``: generator-only L1 mode — do not instantiate or train D; the
      generator objective is reconstruction only.

    Omitting the field preserves existing experiment behavior. A zero
    ``loss.adversarial_weight`` alone does **not** disable discriminator updates.
    """
    train_cfg = cfg.get("training") or {}
    if "adversarial_training" not in train_cfg:
        return True
    value = train_cfg["adversarial_training"]
    if not isinstance(value, bool):
        raise ValueError(
            "training.adversarial_training must be a boolean "
            f"(true/false), got {type(value).__name__}: {value!r}"
        )
    return value


def model_config_with_adversarial(cfg: dict[str, Any]) -> dict[str, Any]:
    """Copy ``cfg['model']`` and inject ``adversarial_training`` from training."""
    model_cfg = dict(cfg.get("model") or {})
    model_cfg["adversarial_training"] = resolve_adversarial_training(cfg)
    return model_cfg


def apply_debug_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Shrink training for fast pipeline verification (not a research run)."""
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("training", {})
    cfg["training"]["epochs"] = 2
    cfg["training"]["batch_size"] = 1
    cfg["training"]["num_workers"] = 0
    cfg["training"]["amp"] = False
    cfg["training"]["debug"] = True
    cfg["training"]["max_batches_per_epoch"] = 2
    cfg["training"]["validate_every"] = 1
    cfg["training"]["save_every"] = 1
    # Do not rewrite image_size — it must match already-preprocessed NPZ slices.
    cfg.setdefault("model", {})
    cfg["model"]["base_channels"] = 16
    # Keep enough downs for 256 inputs; for tiny synthetic 64×64 tests set num_downs in config.
    cfg["model"].setdefault("num_downs", 6)
    cfg.setdefault("augmentation", {})
    cfg["augmentation"]["enabled"] = False
    cfg.setdefault("scheduler", {})
    cfg["scheduler"]["decay_start_epoch"] = 1
    cfg["scheduler"]["total_epochs"] = 2
    return cfg
