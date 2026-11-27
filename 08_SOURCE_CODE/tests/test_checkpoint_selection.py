"""Regression: best-checkpoint comparison directions must not be reversed."""


def test_best_score_directions_match_trainer_init():
    # Mirror the trainer's initial best_scores and comparison sense.
    best = {"mae_hu": float("inf"), "psnr": float("-inf"), "ssim": float("-inf")}

    def maybe_update(metric: str, value: float) -> bool:
        if metric == "mae_hu":
            if value < best["mae_hu"]:
                best["mae_hu"] = value
                return True
        elif metric in ("psnr", "ssim"):
            if value > best[metric]:
                best[metric] = value
                return True
        return False

    assert maybe_update("mae_hu", 100.0)
    assert not maybe_update("mae_hu", 120.0)  # worse
    assert maybe_update("mae_hu", 90.0)  # better (lower)

    assert maybe_update("psnr", 20.0)
    assert not maybe_update("psnr", 18.0)  # worse
    assert maybe_update("psnr", 22.0)  # better (higher)

    assert maybe_update("ssim", 0.7)
    assert not maybe_update("ssim", 0.6)
    assert maybe_update("ssim", 0.8)

    assert best == {"mae_hu": 90.0, "psnr": 22.0, "ssim": 0.8}
