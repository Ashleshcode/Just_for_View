"""Pix2Pix training engine with AMP, checkpointing, and TensorBoard logging."""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from synthrad_sct.config import resolve_adversarial_training
from synthrad_sct.losses import discriminator_loss, generator_loss
from synthrad_sct.training.checkpoint import load_checkpoint, save_checkpoint
from synthrad_sct.training.early_stopping import EarlyStopping
from synthrad_sct.training.review_point import (
    REVIEW_PAUSE_STATUS,
    ReviewCheckpointMeta,
    ReviewConfig,
    build_review_report_payload,
    collect_rng_state,
    restore_rng_state,
    should_trigger_review,
    write_review_reports,
)
from synthrad_sct.training.scheduler import build_scheduler
from synthrad_sct.training.tissue_weight_controller import TissueWeightController
from synthrad_sct.training.validation import (
    save_fixed_sample_panel,
    validate_slices,
    validate_slices_fast,
)
from synthrad_sct.utils.device import gpu_memory_mb
from synthrad_sct.utils.git_info import collect_git_info
from synthrad_sct.utils.performance import build_adam, set_requires_grad

logger = logging.getLogger(__name__)


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


class Pix2PixTrainer:
    def __init__(
        self,
        model,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        cfg: dict[str, Any],
        run_dir: str | Path,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.device = device
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "checkpoints").mkdir(exist_ok=True)
        (self.run_dir / "samples").mkdir(exist_ok=True)
        (self.run_dir / "figures").mkdir(exist_ok=True)

        opt = cfg["optimizer"]
        train_cfg = cfg["training"]
        perf = cfg.get("performance") or {}
        self.adversarial_training = resolve_adversarial_training(cfg)
        model_has_d = getattr(model, "discriminator", None) is not None
        if self.adversarial_training != model_has_d:
            raise ValueError(
                f"training.adversarial_training={self.adversarial_training} is inconsistent "
                f"with model.discriminator={'present' if model_has_d else 'None'}; "
                "build the model with the same flag (see scripts/train.py)."
            )
        fused_adam = bool(perf.get("fused_adam", False)) and device.type == "cuda"
        self.optim_g = build_adam(
            model.generator.parameters(),
            lr=float(opt["learning_rate"]),
            betas=(float(opt["beta1"]), float(opt["beta2"])),
            fused=fused_adam,
        )
        if self.adversarial_training:
            self.optim_d = build_adam(
                model.discriminator.parameters(),
                lr=float(opt["learning_rate"]),
                betas=(float(opt["beta1"]), float(opt["beta2"])),
                fused=fused_adam,
            )
        else:
            self.optim_d = None
        total_epochs = int(train_cfg["epochs"])
        sched_cfg = cfg.get("scheduler", {})
        decay_start = int(sched_cfg.get("decay_start_epoch", total_epochs // 2))
        sched_total = int(sched_cfg.get("total_epochs", total_epochs))
        self.sched_g = build_scheduler(self.optim_g, total_epochs=sched_total, decay_start_epoch=decay_start)
        self.sched_d = (
            build_scheduler(self.optim_d, total_epochs=sched_total, decay_start_epoch=decay_start)
            if self.optim_d is not None
            else None
        )

        self.use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.grad_clip = train_cfg.get("grad_clip")
        self.accum_steps = int(train_cfg.get("grad_accum_steps", 1))
        self.max_batches = train_cfg.get("max_batches_per_epoch")
        self.reuse_generator_forward = bool(perf.get("reuse_generator_forward", False))
        # Discriminator freeze helper only applies in adversarial mode.
        self.freeze_d_for_g = bool(perf.get("freeze_discriminator_for_generator", False)) and (
            self.adversarial_training
        )
        self.channels_last = bool(perf.get("channels_last", False))
        val_cfg = cfg.get("validation") or {}
        self.val_mode = str(val_cfg.get("mode", "full"))  # full | fast
        self.val_skip_ms_ssim = bool(val_cfg.get("skip_ms_ssim", False))
        self.save_sample_every = int(val_cfg.get("save_sample_every", train_cfg.get("validate_every", 1)))

        self.best_scores = {"mae_hu": float("inf"), "psnr": float("-inf"), "ssim": float("-inf")}
        self.start_epoch = 0
        self.early_stopping = EarlyStopping(cfg.get("early_stopping"))
        self.review = ReviewConfig.from_cfg(cfg.get("review"))
        self.review_meta = ReviewCheckpointMeta()
        self.stop_status = "running"
        loss_cfg = cfg.get("loss") or {}
        at_cfg = loss_cfg.get("adaptive_tissue_l1") or {}
        bw_cfg = loss_cfg.get("bone_weighted_l1") or {}
        db_cfg = loss_cfg.get("dense_bone_l1") or {}
        n_special = (
            int(bool(at_cfg.get("enabled", False)))
            + int(bool(bw_cfg.get("enabled", False)))
            + int(bool(db_cfg.get("enabled", False)))
        )
        if n_special > 1:
            raise ValueError(
                "At most one of bone_weighted_l1, adaptive_tissue_l1, or dense_bone_l1 "
                "may be enabled; disable the others for a controlled ablation."
            )
        self.tissue_controller = TissueWeightController(at_cfg)
        self.dense_bone_enabled = bool(db_cfg.get("enabled", False))
        self.writer = SummaryWriter(log_dir=str(self.run_dir / "tb"))
        self.fixed_val_batch = None
        if val_loader is not None:
            try:
                self.fixed_val_batch = next(iter(val_loader))
            except StopIteration:
                self.fixed_val_batch = None

        self.git_commit = collect_git_info().get("commit")
        self.experiment_id = self.run_dir.name
        self.seed = cfg.get("reproducibility", {}).get("seed")

    def load_generator_weights_only(self, checkpoint: str | Path) -> dict[str, Any]:
        """Load generator weights for a warm start; keep fresh optim/sched/epoch.

        Unlike ``resume``, this does **not** restore optimizer, scheduler, scaler,
        early-stopping, RNG, or ``start_epoch``. Intended for starting a new
        experiment (e.g. dense-guide) from a frozen V1 ``best_mae.pt``.
        """
        state = load_checkpoint(checkpoint, self.model, device=self.device)
        logger.info(
            "Loaded generator weights only from %s (optim/sched/scaler/epoch not restored; "
            "start_epoch remains %s)",
            checkpoint,
            self.start_epoch,
        )
        return state

    def resume(self, checkpoint: str | Path, *, approve_review: bool = False) -> None:
        state = load_checkpoint(
            checkpoint,
            self.model,
            self.optim_g,
            self.optim_d,
            self.sched_g,
            self.sched_d,
            self.scaler,
            device=self.device,
        )
        self.start_epoch = int(state.get("epoch", -1)) + 1
        self.best_scores.update(state.get("best_scores") or {})
        self.early_stopping.load_state_dict(state.get("early_stopping"))
        self.tissue_controller.load_state_dict(state.get("tissue_weight_controller"))
        self.review_meta = ReviewCheckpointMeta.from_dict(state.get("review"))
        if approve_review or self.review.continue_approved:
            # Explicit human approval clears the pause gate for this process.
            self.review_meta.awaiting_approval = False
            self.review_meta.approved = True
            self.review_meta.triggered = True
        # Past the review epoch ⇒ never re-pause (resume beyond review).
        if self.review.enabled and self.start_epoch > self.review.epoch:
            self.review_meta.triggered = True
        restore_rng_state(state.get("rng_state"))
        logger.info(
            "Resumed from %s at epoch %s | %s | tissue_w=%s n_updates=%s | review=%s",
            checkpoint,
            self.start_epoch,
            self.early_stopping.status_log(self.start_epoch - 1),
            self.tissue_controller.coefficients,
            self.tissue_controller.n_updates,
            self.review_meta.to_dict(),
        )

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        n = 0
        loss_cfg = self.cfg["loss"]
        pre = self.cfg.get("preprocessing", {})
        t0 = time.perf_counter()
        self.optim_g.zero_grad(set_to_none=True)
        if self.optim_d is not None:
            self.optim_d.zero_grad(set_to_none=True)
        totals_t: dict[str, torch.Tensor] = {}
        # Accumulate tissue stats on-device; sync once at epoch end (avoid per-batch .float()).
        tissue_abs_t: dict[str, torch.Tensor] | None = None
        tissue_n_t: dict[str, torch.Tensor] | None = None
        eff_w_sum_t: dict[str, torch.Tensor] | None = None
        eff_w_batches_t: dict[str, torch.Tensor] | None = None
        dense_totals_t: dict[str, torch.Tensor] | None = None
        tissue_coeffs = self.tissue_controller.coefficients
        # Placeholder for generator-only logging (never stepped / never backpropped).
        d_loss_logged = torch.zeros((), device=self.device)

        for bi, batch in enumerate(self.train_loader):
            if self.max_batches is not None and bi >= int(self.max_batches):
                break
            mr = batch["mr"].to(self.device, non_blocking=True)
            ct = batch["ct"].to(self.device, non_blocking=True)
            if self.channels_last:
                mr = mr.contiguous(memory_format=torch.channels_last)
                ct = ct.contiguous(memory_format=torch.channels_last)
            mask = batch.get("mask")
            if mask is not None:
                mask = mask.to(self.device, non_blocking=True)
                if self.channels_last:
                    mask = mask.contiguous(memory_format=torch.channels_last)

            if self.adversarial_training:
                # --- Discriminator update path ---
                set_requires_grad(self.model.discriminator, True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    fake = self.model.generator(mr)
                    d_real = self.model.discriminator(mr, ct)
                    d_fake = self.model.discriminator(mr, fake.detach())
                    d_loss = discriminator_loss(d_real, d_fake) / self.accum_steps
                self.scaler.scale(d_loss).backward()

                # --- Generator update path (adversarial) ---
                if self.freeze_d_for_g:
                    set_requires_grad(self.model.discriminator, False)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    if not self.reuse_generator_forward:
                        # Baseline semantics: second stochastic G forward (Dropout resampled).
                        fake = self.model.generator(mr)
                    # Fresh D forward for G adversarial term (required after D grads accumulated;
                    # with freeze_d_for_g, D weights are unchanged until step below).
                    d_fake_for_g = self.model.discriminator(mr, fake)
                    g_loss, parts = generator_loss(
                        d_fake_for_g,
                        fake,
                        ct,
                        float(loss_cfg.get("adversarial_weight", 1.0)),
                        float(loss_cfg.get("l1_weight", 100.0)),
                        patient_mask=mask,
                        bone_weighted_l1=loss_cfg.get("bone_weighted_l1"),
                        adaptive_tissue_l1=loss_cfg.get("adaptive_tissue_l1"),
                        dense_bone_l1=loss_cfg.get("dense_bone_l1"),
                        tissue_weights=tissue_coeffs if self.tissue_controller.enabled else None,
                        ct_min_hu=float(pre.get("ct_min_hu", -1024.0)),
                        ct_max_hu=float(pre.get("ct_max_hu", 3071.0)),
                        adversarial_training=True,
                        ssim_weight=float(loss_cfg.get("ssim_weight", 0.0)),
                        ssim_data_range=float(loss_cfg.get("ssim_data_range", 2.0)),
                    )
                    g_loss = g_loss / self.accum_steps
                self.scaler.scale(g_loss).backward()

                if (bi + 1) % self.accum_steps == 0:
                    if self.grad_clip:
                        self.scaler.unscale_(self.optim_d)
                        self.scaler.unscale_(self.optim_g)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.discriminator.parameters(), float(self.grad_clip)
                        )
                        torch.nn.utils.clip_grad_norm_(
                            self.model.generator.parameters(), float(self.grad_clip)
                        )
                    self.scaler.step(self.optim_d)
                    self.scaler.step(self.optim_g)
                    self.scaler.update()
                    self.optim_g.zero_grad(set_to_none=True)
                    self.optim_d.zero_grad(set_to_none=True)

                d_loss_logged = d_loss.detach() * self.accum_steps
            else:
                # --- Generator-only path (no discriminator): L1 ± SSIM ---
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    fake = self.model.generator(mr)
                    g_loss, parts = generator_loss(
                        None,
                        fake,
                        ct,
                        float(loss_cfg.get("adversarial_weight", 1.0)),
                        float(loss_cfg.get("l1_weight", 100.0)),
                        patient_mask=mask,
                        bone_weighted_l1=loss_cfg.get("bone_weighted_l1"),
                        adaptive_tissue_l1=loss_cfg.get("adaptive_tissue_l1"),
                        dense_bone_l1=loss_cfg.get("dense_bone_l1"),
                        tissue_weights=tissue_coeffs if self.tissue_controller.enabled else None,
                        ct_min_hu=float(pre.get("ct_min_hu", -1024.0)),
                        ct_max_hu=float(pre.get("ct_max_hu", 3071.0)),
                        adversarial_training=False,
                        ssim_weight=float(loss_cfg.get("ssim_weight", 0.0)),
                        ssim_data_range=float(loss_cfg.get("ssim_data_range", 2.0)),
                    )
                    g_loss = g_loss / self.accum_steps
                self.scaler.scale(g_loss).backward()

                if (bi + 1) % self.accum_steps == 0:
                    if self.grad_clip:
                        self.scaler.unscale_(self.optim_g)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.generator.parameters(), float(self.grad_clip)
                        )
                    self.scaler.step(self.optim_g)
                    self.scaler.update()
                    self.optim_g.zero_grad(set_to_none=True)

                d_loss_logged = fake.new_tensor(float("nan"))

            # Accumulate on-device; single host sync at epoch end.
            if n == 0:
                totals_t = {
                    "g_total": parts["total"].detach(),
                    "g_gan": parts["gan"].detach(),
                    "g_l1": parts["l1"].detach(),
                    "g_ssim": parts["ssim"].detach(),
                    "d": d_loss_logged,
                }
                if self.dense_bone_enabled:
                    dense_totals_t = {
                        "l1_global": parts["l1_global"].detach().float(),
                        "l1_dense": parts["l1_dense"].detach().float(),
                        "l1_dense_weighted": parts["l1_dense_weighted"].detach().float(),
                        "n_dense": parts["n_dense"].detach().float(),
                        "n_pixels": parts["n_pixels"].detach().float(),
                        "dense_fraction": parts["dense_fraction"].detach().float(),
                        "l1_dense_to_global_ratio": parts["l1_dense_to_global_ratio"]
                        .detach()
                        .float(),
                        "lambda_dense": parts["lambda_dense"].detach().float(),
                    }
            else:
                totals_t["g_total"] = totals_t["g_total"] + parts["total"].detach()
                totals_t["g_gan"] = totals_t["g_gan"] + parts["gan"].detach()
                totals_t["g_l1"] = totals_t["g_l1"] + parts["l1"].detach()
                totals_t["g_ssim"] = totals_t["g_ssim"] + parts["ssim"].detach()
                totals_t["d"] = totals_t["d"] + d_loss_logged
                if self.dense_bone_enabled and dense_totals_t is not None:
                    dense_totals_t["l1_global"] = (
                        dense_totals_t["l1_global"] + parts["l1_global"].detach().float()
                    )
                    dense_totals_t["l1_dense"] = (
                        dense_totals_t["l1_dense"] + parts["l1_dense"].detach().float()
                    )
                    dense_totals_t["l1_dense_weighted"] = (
                        dense_totals_t["l1_dense_weighted"]
                        + parts["l1_dense_weighted"].detach().float()
                    )
                    dense_totals_t["n_dense"] = (
                        dense_totals_t["n_dense"] + parts["n_dense"].detach().float()
                    )
                    dense_totals_t["n_pixels"] = (
                        dense_totals_t["n_pixels"] + parts["n_pixels"].detach().float()
                    )
                    dense_totals_t["dense_fraction"] = (
                        dense_totals_t["dense_fraction"]
                        + parts["dense_fraction"].detach().float()
                    )
                    dense_totals_t["l1_dense_to_global_ratio"] = (
                        dense_totals_t["l1_dense_to_global_ratio"]
                        + parts["l1_dense_to_global_ratio"].detach().float()
                    )
                    dense_totals_t["lambda_dense"] = parts["lambda_dense"].detach().float()

            if self.tissue_controller.enabled:
                if tissue_abs_t is None:
                    # Always accumulate tissue bookkeeping in float32. Under AMP the
                    # loss path may emit fp16 stats; epoch-long fp16 sums overflow
                    # at 256²×batch and yield L1_unw air/soft/bone = nan.
                    zero = torch.zeros((), device=self.device, dtype=torch.float32)
                    tissue_abs_t = {k: zero.clone() for k in ("air", "soft", "bone")}
                    tissue_n_t = {k: zero.clone() for k in ("air", "soft", "bone")}
                    eff_w_sum_t = {k: zero.clone() for k in ("air", "soft", "bone", "outside")}
                    eff_w_batches_t = {k: zero.clone() for k in ("air", "soft", "bone", "outside")}
                assert tissue_abs_t is not None and tissue_n_t is not None
                assert eff_w_sum_t is not None and eff_w_batches_t is not None
                for key in ("air", "soft", "bone"):
                    tissue_abs_t[key] = tissue_abs_t[key] + parts[f"abs_sum_{key}"].detach().float()
                    tissue_n_t[key] = tissue_n_t[key] + parts[f"n_{key}"].detach().float()
                    eff = parts[f"eff_w_{key}"].detach().float()
                    # Accumulate only finite effective weights (NaN → skip).
                    finite = torch.isfinite(eff).to(dtype=torch.float32)
                    eff_w_sum_t[key] = eff_w_sum_t[key] + torch.nan_to_num(eff, nan=0.0) * finite
                    eff_w_batches_t[key] = eff_w_batches_t[key] + finite
                eff_out = parts["eff_w_outside"].detach().float()
                finite_out = torch.isfinite(eff_out).to(dtype=torch.float32)
                eff_w_sum_t["outside"] = eff_w_sum_t["outside"] + torch.nan_to_num(eff_out, nan=0.0) * finite_out
                eff_w_batches_t["outside"] = eff_w_batches_t["outside"] + finite_out
            n += 1

        if self.freeze_d_for_g:
            set_requires_grad(self.model.discriminator, True)

        duration = time.perf_counter() - t0
        if n == 0:
            averages = {k: 0.0 for k in ("g_total", "g_gan", "g_l1", "g_ssim", "d")}
        else:
            averages = {k: float(v) / n for k, v in totals_t.items()}
        averages["adversarial_training"] = 1.0 if self.adversarial_training else 0.0
        averages["lr"] = float(self.optim_g.param_groups[0]["lr"])
        averages["epoch_seconds"] = duration
        averages["steps"] = float(n)
        mem = gpu_memory_mb()
        if mem is not None:
            averages["gpu_mem_mb"] = mem

        if self.dense_bone_enabled:
            if dense_totals_t is None or n == 0:
                for key in (
                    "l1_global",
                    "l1_dense",
                    "l1_dense_weighted",
                    "n_dense",
                    "n_global_l1",
                    "dense_fraction",
                    "l1_dense_to_global_ratio",
                    "lambda_dense",
                ):
                    averages[key] = float("nan")
            else:
                averages["l1_global"] = float(dense_totals_t["l1_global"].item()) / n
                averages["l1_dense"] = float(dense_totals_t["l1_dense"].item()) / n
                averages["l1_dense_weighted"] = (
                    float(dense_totals_t["l1_dense_weighted"].item()) / n
                )
                averages["n_dense"] = float(dense_totals_t["n_dense"].item()) / n
                averages["n_global_l1"] = float(dense_totals_t["n_pixels"].item()) / n
                averages["dense_fraction"] = float(dense_totals_t["dense_fraction"].item()) / n
                averages["l1_dense_to_global_ratio"] = (
                    float(dense_totals_t["l1_dense_to_global_ratio"].item()) / n
                )
                averages["lambda_dense"] = float(dense_totals_t["lambda_dense"].item())
                self.writer.add_scalar("train/l1_global", averages["l1_global"], epoch)
                self.writer.add_scalar("train/l1_dense", averages["l1_dense"], epoch)
                self.writer.add_scalar(
                    "train/l1_dense_weighted", averages["l1_dense_weighted"], epoch
                )
                self.writer.add_scalar("train/dense_fraction", averages["dense_fraction"], epoch)
                self.writer.add_scalar("train/n_dense", averages["n_dense"], epoch)

        if self.tissue_controller.enabled:
            epoch_tissue = {}
            if tissue_abs_t is None or tissue_n_t is None or eff_w_sum_t is None or eff_w_batches_t is None:
                for key in ("air", "soft", "bone"):
                    epoch_tissue[key] = float("nan")
                    averages[f"tissue_l1_{key}"] = float("nan")
                    averages[f"coeff_{key}"] = float(tissue_coeffs[key])
                    averages[f"eff_w_{key}"] = float("nan")
                averages["eff_w_outside"] = float("nan")
            else:
                # One host sync for all tissue counters.
                abs_host = {k: float(tissue_abs_t[k].item()) for k in ("air", "soft", "bone")}
                n_host = {k: float(tissue_n_t[k].item()) for k in ("air", "soft", "bone")}
                eff_sum_host = {k: float(eff_w_sum_t[k].item()) for k in ("air", "soft", "bone", "outside")}
                eff_n_host = {k: float(eff_w_batches_t[k].item()) for k in ("air", "soft", "bone", "outside")}
                for key in ("air", "soft", "bone"):
                    if n_host[key] > 0:
                        epoch_tissue[key] = abs_host[key] / n_host[key]
                    else:
                        epoch_tissue[key] = float("nan")
                    averages[f"tissue_l1_{key}"] = epoch_tissue[key]
                    averages[f"coeff_{key}"] = float(tissue_coeffs[key])
                    if eff_n_host[key] > 0:
                        averages[f"eff_w_{key}"] = eff_sum_host[key] / eff_n_host[key]
                    else:
                        averages[f"eff_w_{key}"] = float("nan")
                averages["eff_w_outside"] = (
                    eff_sum_host["outside"] / eff_n_host["outside"]
                    if eff_n_host["outside"] > 0
                    else float("nan")
                )
            update_info = self.tissue_controller.record_epoch_losses(epoch, epoch_tissue)
            averages["tissue_controller_updated"] = float(update_info["updated"])
            averages["tissue_n_updates"] = float(self.tissue_controller.n_updates)
            for key in ("air", "soft", "bone"):
                averages[f"coeff_after_{key}"] = float(self.tissue_controller.weights[key])
            logger.info(
                "Epoch %s tissue | L1_unw air=%.5f soft=%.5f bone=%.5f | "
                "coeffs air=%.3f soft=%.3f bone=%.3f | updated=%s",
                epoch,
                epoch_tissue["air"],
                epoch_tissue["soft"],
                epoch_tissue["bone"],
                self.tissue_controller.weights["air"],
                self.tissue_controller.weights["soft"],
                self.tissue_controller.weights["bone"],
                update_info["updated"],
            )
            _append_csv(
                self.run_dir / "tissue_weights.csv",
                {
                    "epoch": epoch,
                    "l1_air": epoch_tissue["air"],
                    "l1_soft": epoch_tissue["soft"],
                    "l1_bone": epoch_tissue["bone"],
                    "coeff_air": tissue_coeffs["air"],
                    "coeff_soft": tissue_coeffs["soft"],
                    "coeff_bone": tissue_coeffs["bone"],
                    "coeff_air_after": self.tissue_controller.weights["air"],
                    "coeff_soft_after": self.tissue_controller.weights["soft"],
                    "coeff_bone_after": self.tissue_controller.weights["bone"],
                    "eff_w_air": averages["eff_w_air"],
                    "eff_w_soft": averages["eff_w_soft"],
                    "eff_w_bone": averages["eff_w_bone"],
                    "eff_w_outside": averages["eff_w_outside"],
                    "updated": int(update_info["updated"]),
                    "n_updates": self.tissue_controller.n_updates,
                    "skipped_reason": update_info.get("skipped_reason", ""),
                },
            )
            for key in ("air", "soft", "bone"):
                self.writer.add_scalar(f"tissue/l1_{key}", epoch_tissue[key], epoch)
                self.writer.add_scalar(f"tissue/coeff_{key}", self.tissue_controller.weights[key], epoch)

        if self.adversarial_training:
            logger.info(
                "Epoch %s train | G=%.4f (GAN=%.4f L1=%.4f SSIM=%.4f) D=%.4f LR=%.6f time=%.1fs",
                epoch,
                averages["g_total"],
                averages["g_gan"],
                averages["g_l1"],
                averages["g_ssim"],
                averages["d"],
                averages["lr"],
                duration,
            )
        else:
            logger.info(
                "Epoch %s train | G=%.4f (L1=%.4f SSIM=%.4f, adversarial_training=false) "
                "LR=%.6f time=%.1fs",
                epoch,
                averages["g_total"],
                averages["g_l1"],
                averages["g_ssim"],
                averages["lr"],
                duration,
            )
        return averages

    def _save_all(self, epoch: int, tag: str | None = None) -> None:
        common = dict(
            model=self.model,
            optim_g=self.optim_g,
            optim_d=self.optim_d,
            sched_g=self.sched_g,
            sched_d=self.sched_d,
            scaler=self.scaler,
            epoch=epoch,
            config=self.cfg,
            best_scores=self.best_scores,
            early_stopping=self.early_stopping.state_dict(),
            tissue_weight_controller=self.tissue_controller.state_dict(),
            review=self.review_meta.to_dict(),
            rng_state=collect_rng_state(),
            experiment_id=self.experiment_id,
            seed=self.seed,
            git_commit=self.git_commit,
        )
        save_checkpoint(self.run_dir / "checkpoints" / "latest.pt", **common)
        save_checkpoint(self.run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt", **common)
        if tag:
            save_checkpoint(self.run_dir / "checkpoints" / f"{tag}.pt", **common)
        # Do not prune prior epoch_*.pt. Storage preflight warns/blocks on disk;
        # it never auto-deletes research artifacts.

    def _handle_review_pause(self, epoch: int) -> None:
        """Save review checkpoint + reports and mark pause (does not auto-decide)."""
        self.review_meta = ReviewCheckpointMeta(
            triggered=True,
            paused_at_epoch=epoch,
            awaiting_approval=True,
            approved=False,
        )
        review_tag = f"epoch_{epoch:04d}_review"
        self._save_all(epoch, tag=review_tag)
        ckpt_dir = self.run_dir / "checkpoints"
        review_ckpt = ckpt_dir / f"{review_tag}.pt"
        project = str((self.cfg.get("project") or {}).get("name", ""))
        resume_cmd = (
            f"python scripts/train.py "
            f"--config configs/pix2pix_256_hn_adaptive_tissue_review75.yaml "
            f"--resume \"{review_ckpt}\" "
            f"--run-dir \"{self.run_dir}\" "
            f"--approve-review"
        )
        payload = build_review_report_payload(
            run_dir=self.run_dir,
            epoch=epoch,
            review=self.review,
            best_scores=dict(self.best_scores),
            early_stopping=self.early_stopping.state_dict(),
            tissue_controller=self.tissue_controller.state_dict(),
            learning_rate=float(self.optim_g.param_groups[0]["lr"]),
            checkpoint_paths={
                "review": str(review_ckpt),
                "latest": str(ckpt_dir / "latest.pt"),
                "best_mae": str(ckpt_dir / "best_mae.pt"),
                "epoch": str(ckpt_dir / f"epoch_{epoch:04d}.pt"),
            },
            resume_command=resume_cmd,
            project_name=project,
        )
        json_path, md_path = write_review_reports(self.run_dir, payload)
        self.stop_status = REVIEW_PAUSE_STATUS
        (self.run_dir / "review_pause_status.txt").write_text(
            f"status={REVIEW_PAUSE_STATUS}\n"
            f"paused_at_epoch={epoch}\n"
            f"next_epoch={epoch + 1}\n"
            f"report_json={json_path}\n"
            f"report_md={md_path}\n"
            f"checkpoint={review_ckpt}\n"
            "NOTE: This is NOT successful completion of the full epoch schedule.\n"
            "Do not use the internal test set to decide continuation.\n",
            encoding="utf-8",
        )
        logger.info(
            "REVIEW PAUSE at epoch %s | reports=%s , %s | checkpoint=%s | "
            "status=%s (not full-schedule completion). Resume only with --approve-review.",
            epoch,
            json_path,
            md_path,
            review_ckpt,
            REVIEW_PAUSE_STATUS,
        )

    def fit(self) -> Path:
        train_cfg = self.cfg["training"]
        epochs = int(train_cfg["epochs"])
        validate_every = int(train_cfg.get("validate_every", 1))
        save_every = int(train_cfg.get("save_every", 5))
        pre = self.cfg.get("preprocessing", {})
        ct_min = float(pre.get("ct_min_hu", -1024))
        ct_max = float(pre.get("ct_max_hu", 3071))
        stopped_early = False
        review_paused = False
        epoch = self.start_epoch - 1

        for epoch in range(self.start_epoch, epochs):
            train_metrics = self._train_epoch(epoch)
            self.writer.add_scalar("train/g_total", train_metrics["g_total"], epoch)
            self.writer.add_scalar("train/g_l1", train_metrics["g_l1"], epoch)
            self.writer.add_scalar("train/g_ssim", train_metrics.get("g_ssim", 0.0), epoch)
            self.writer.add_scalar(
                "train/adversarial_training",
                1.0 if self.adversarial_training else 0.0,
                epoch,
            )
            if self.adversarial_training:
                self.writer.add_scalar("train/g_gan", train_metrics["g_gan"], epoch)
                self.writer.add_scalar("train/d", train_metrics["d"], epoch)
            self.writer.add_scalar("train/lr", train_metrics["lr"], epoch)
            _append_csv(self.run_dir / "train_metrics.csv", {"epoch": epoch, **train_metrics})

            if self.val_loader is not None and (epoch + 1) % validate_every == 0:
                if self.val_mode == "fast":
                    val_metrics = validate_slices_fast(
                        self.model.generator,
                        self.val_loader,
                        self.device,
                        ct_min_hu=ct_min,
                        ct_max_hu=ct_max,
                        max_batches=self.max_batches,
                    )
                else:
                    val_metrics = validate_slices(
                        self.model.generator,
                        self.val_loader,
                        self.device,
                        ct_min_hu=ct_min,
                        ct_max_hu=ct_max,
                        max_batches=self.max_batches,
                        skip_ms_ssim=self.val_skip_ms_ssim,
                    )
                if val_metrics:
                    for k, v in val_metrics.items():
                        self.writer.add_scalar(f"val/{k}", v, epoch)
                    _append_csv(self.run_dir / "val_metrics.csv", {"epoch": epoch, **val_metrics})
                    # Omit structural metrics from the log when keys are absent
                    # (fast mode or skip_ms_ssim). Never print NaN as a fake score.
                    has_ssim = "ssim" in val_metrics
                    has_ms = "ms_ssim" in val_metrics
                    if has_ssim and has_ms:
                        logger.info(
                            "Epoch %s val | MAE=%.2f RMSE=%.2f PSNR=%.2f SSIM=%.4f MS-SSIM=%.4f",
                            epoch,
                            val_metrics.get("mae_hu", float("nan")),
                            val_metrics.get("rmse_hu", float("nan")),
                            val_metrics.get("psnr", float("nan")),
                            val_metrics["ssim"],
                            val_metrics["ms_ssim"],
                        )
                    elif has_ssim:
                        logger.info(
                            "Epoch %s val | MAE=%.2f RMSE=%.2f PSNR=%.2f SSIM=%.4f "
                            "(MS-SSIM not computed; skip_ms_ssim=%s)",
                            epoch,
                            val_metrics.get("mae_hu", float("nan")),
                            val_metrics.get("rmse_hu", float("nan")),
                            val_metrics.get("psnr", float("nan")),
                            val_metrics["ssim"],
                            self.val_skip_ms_ssim,
                        )
                    else:
                        logger.info(
                            "Epoch %s val | MAE=%.2f RMSE=%.2f PSNR=%.2f "
                            "(SSIM/MS-SSIM not computed in validation.mode=%s)",
                            epoch,
                            val_metrics.get("mae_hu", float("nan")),
                            val_metrics.get("rmse_hu", float("nan")),
                            val_metrics.get("psnr", float("nan")),
                            self.val_mode,
                        )
                    # Checkpoint selection uses validation metrics only (never test).
                    if val_metrics.get("mae_hu", float("inf")) < self.best_scores["mae_hu"]:
                        self.best_scores["mae_hu"] = val_metrics["mae_hu"]
                        self._save_all(epoch, tag="best_mae")
                    if "psnr" in val_metrics and val_metrics.get("psnr", float("-inf")) > self.best_scores["psnr"]:
                        self.best_scores["psnr"] = val_metrics["psnr"]
                        self._save_all(epoch, tag="best_psnr")
                    if "ssim" in val_metrics and val_metrics.get("ssim", float("-inf")) > self.best_scores["ssim"]:
                        self.best_scores["ssim"] = val_metrics["ssim"]
                        self._save_all(epoch, tag="best_ssim")

                    should_stop = False
                    if self.early_stopping.enabled:
                        should_stop = self.early_stopping.step(
                            epoch, val_metrics, max_epochs=epochs
                        )
                        current_mae = val_metrics.get("mae_hu")
                        logger.info(self.early_stopping.status_log(epoch, current_mae))
                        self.writer.add_scalar(
                            "early_stop/bad_checks",
                            self.early_stopping.bad_checks,
                            epoch,
                        )
                        if self.early_stopping.best_score is not None:
                            self.writer.add_scalar(
                                "early_stop/best_val_mae",
                                self.early_stopping.best_score,
                                epoch,
                            )
                        _append_csv(
                            self.run_dir / "early_stopping.csv",
                            {
                                "epoch": epoch,
                                "val_mae": current_mae,
                                "best_val_mae": self.early_stopping.best_score,
                                "best_epoch": self.early_stopping.best_epoch,
                                "bad_checks": self.early_stopping.bad_checks,
                                "patience": self.early_stopping.patience,
                                "n_checks": self.early_stopping.n_checks,
                                "stopped": int(self.early_stopping.stopped),
                                "enabled": int(self.early_stopping.enabled),
                            },
                        )
                        if should_stop:
                            stopped_early = True
                            logger.info(
                                "Early stopping at epoch %s | %s",
                                epoch,
                                self.early_stopping.stop_reason,
                            )

                if self.fixed_val_batch is not None and (epoch + 1) % max(self.save_sample_every, 1) == 0:
                    save_fixed_sample_panel(
                        self.model.generator,
                        self.fixed_val_batch,
                        self.device,
                        self.run_dir / "samples" / f"epoch_{epoch:04d}_sample.png",
                        ct_min_hu=ct_min,
                        ct_max_hu=ct_max,
                    )

            # Always step schedulers for the completed epoch before any break.
            self.sched_g.step()
            if self.sched_d is not None:
                self.sched_d.step()
            if (
                (epoch + 1) % save_every == 0
                or epoch == epochs - 1
                or stopped_early
            ):
                self._save_all(epoch)

            # Review pause: after val, scheduler, saves, and controller bookkeeping.
            if should_trigger_review(
                epoch,
                self.review,
                already_triggered=bool(self.review_meta.triggered),
                early_stopped=stopped_early,
            ):
                self._handle_review_pause(epoch)
                review_paused = True
                break

            if stopped_early:
                break
        else:
            if self.early_stopping.enabled and not review_paused:
                self.early_stopping.mark_max_epochs_reached(epochs)
                logger.info(
                    "Training finished: maximum epoch count reached (%s).",
                    epochs,
                )

        if review_paused:
            self.stop_status = REVIEW_PAUSE_STATUS
        elif stopped_early:
            self.stop_status = "early_stopped"
        else:
            self.stop_status = "completed"

        if self.early_stopping.enabled and not review_paused:
            if stopped_early:
                (self.run_dir / "early_stopping_reason.txt").write_text(
                    f"stopped_epoch={epoch}\n{self.early_stopping.stop_reason}\n",
                    encoding="utf-8",
                )
            elif self.early_stopping.stop_reason:
                (self.run_dir / "early_stopping_reason.txt").write_text(
                    self.early_stopping.stop_reason + "\n",
                    encoding="utf-8",
                )

        scores_payload: dict[str, Any] = dict(self.best_scores)
        if self.early_stopping.enabled:
            scores_payload["early_stopping"] = self.early_stopping.state_dict()
        scores_payload["stop_status"] = self.stop_status
        if review_paused:
            scores_payload["review"] = self.review_meta.to_dict()
        (self.run_dir / "best_scores.json").write_text(
            json.dumps(scores_payload, indent=2),
            encoding="utf-8",
        )
        self.writer.close()
        return self.run_dir


# Backwards-compatible thin wrapper used by older scripts/tests.
def train_epoch(model, loader, optim_g, optim_d, device, loss_config):
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        mr = batch["mr"].to(device)
        ct = batch["ct"].to(device)
        optim_d.zero_grad()
        fake = model.generator(mr)
        d_loss = discriminator_loss(model.discriminator(mr, ct), model.discriminator(mr, fake.detach()))
        d_loss.backward()
        optim_d.step()
        optim_g.zero_grad()
        fake = model.generator(mr)
        mask = batch.get("mask")
        if mask is not None:
            mask = mask.to(device)
        g_loss, _ = generator_loss(
            model.discriminator(mr, fake),
            fake,
            ct,
            loss_config.get("adversarial_weight", 1.0),
            loss_config.get("l1_weight", 100.0),
            patient_mask=mask,
            bone_weighted_l1=loss_config.get("bone_weighted_l1"),
            adaptive_tissue_l1=loss_config.get("adaptive_tissue_l1"),
            dense_bone_l1=loss_config.get("dense_bone_l1"),
            tissue_weights=loss_config.get("tissue_weights"),
            ct_min_hu=float(loss_config.get("ct_min_hu", -1024.0)),
            ct_max_hu=float(loss_config.get("ct_max_hu", 3071.0)),
        )
        g_loss.backward()
        optim_g.step()
        total += float(g_loss.item())
        n += 1
    return total / max(n, 1)
