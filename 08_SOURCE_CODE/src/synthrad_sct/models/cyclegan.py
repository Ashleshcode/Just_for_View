"""CycleGAN extension point (not implemented in the primary Pix2Pix baseline)."""

from __future__ import annotations


class CycleGAN:
    """Placeholder for a future unpaired MRI↔CT CycleGAN baseline.

    Register via ``register_model('cyclegan', ...)`` when implemented.
    Do not use this class for experiments until a full implementation lands.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "CycleGAN is a planned extension. The primary baseline is Pix2Pix. "
            "See docs/PROJECT_SPEC.md."
        )
