from pathlib import Path

import torch

from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint, save_checkpoint
from synthrad_sct.training.scheduler import build_scheduler


def test_checkpoint_roundtrip(tmp_path: Path):
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=1e-4)
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=1e-4)
    sched_g = build_scheduler(opt_g, total_epochs=10, decay_start_epoch=5)
    sched_d = build_scheduler(opt_d, total_epochs=10, decay_start_epoch=5)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for _ in range(4):
        sched_g.step()
        sched_d.step()
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optim_g=opt_g,
        optim_d=opt_d,
        sched_g=sched_g,
        sched_d=sched_d,
        scaler=scaler,
        epoch=3,
        config={"a": 1},
        best_scores={"mae_hu": 12.0},
        early_stopping={"bad_checks": 2, "best_score": 12.0, "best_epoch": 1},
    )
    model2 = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    opt_g2 = torch.optim.Adam(model2.generator.parameters(), lr=1e-4)
    opt_d2 = torch.optim.Adam(model2.discriminator.parameters(), lr=1e-4)
    sched_g2 = build_scheduler(opt_g2, total_epochs=10, decay_start_epoch=5)
    sched_d2 = build_scheduler(opt_d2, total_epochs=10, decay_start_epoch=5)
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    state = load_checkpoint(path, model2, opt_g2, opt_d2, sched_g2, sched_d2, scaler2)
    assert state["epoch"] == 3
    assert state["best_scores"]["mae_hu"] == 12.0
    assert state["early_stopping"]["bad_checks"] == 2
    assert state["early_stopping"]["best_score"] == 12.0
    assert sched_g2.state_dict()["last_epoch"] == sched_g.state_dict()["last_epoch"]
