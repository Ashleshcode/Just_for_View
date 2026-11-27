import torch

from synthrad_sct.training.scheduler import build_scheduler, lr_multiplier


def test_lr_multiplier_pix2pix_100_50():
    assert lr_multiplier(0, decay_start_epoch=50, total_epochs=100) == 1.0
    assert lr_multiplier(49, decay_start_epoch=50, total_epochs=100) == 1.0
    assert lr_multiplier(50, decay_start_epoch=50, total_epochs=100) == 1.0
    assert abs(lr_multiplier(51, decay_start_epoch=50, total_epochs=100) - (1 - 1 / 49)) < 1e-9
    assert lr_multiplier(99, decay_start_epoch=50, total_epochs=100) == 0.0


def test_scheduler_connected_and_decays():
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([param], lr=2e-4)
    sched = build_scheduler(opt, total_epochs=100, decay_start_epoch=50)
    for _ in range(100):
        opt.step()  # trainer order: optimizer then scheduler
        sched.step()
    # After final epoch step, LR factor is 0
    assert abs(opt.param_groups[0]["lr"]) < 1e-12
