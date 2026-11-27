"""Pix2Pix linear learning-rate decay schedule."""

from __future__ import annotations

import torch


def lr_multiplier(epoch: int, *, decay_start_epoch: int, total_epochs: int) -> float:
    """Return the LR scale factor for ``epoch`` (0-indexed, after that epoch's ``step``).

    Constant (=1) for ``epoch < decay_start_epoch``.
    Then linearly decays to 0 by ``epoch == total_epochs - 1``.
    """
    if decay_start_epoch >= total_epochs:
        raise ValueError("decay_start_epoch must be < total_epochs")
    if epoch < decay_start_epoch:
        return 1.0
    denom = float((total_epochs - 1) - decay_start_epoch)
    if denom <= 0:
        return 0.0
    progress = (epoch - decay_start_epoch) / denom
    return max(0.0, 1.0 - progress)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_epochs: int,
    decay_start_epoch: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Constant LR until ``decay_start_epoch``, then linear decay to 0 at last epoch.

    Connected via ``optimizer``; the trainer must call ``scheduler.step()`` once per epoch
    after the training step (Pix2PixTrainer does this).
    """
    if decay_start_epoch >= total_epochs:
        raise ValueError("decay_start_epoch must be < total_epochs")

    def lr_lambda(epoch: int) -> float:
        return lr_multiplier(epoch, decay_start_epoch=decay_start_epoch, total_epochs=total_epochs)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
