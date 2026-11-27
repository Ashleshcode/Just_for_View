"""Future uncertainty / confidence estimation interface.

Error maps (require GT CT) are NOT uncertainty maps (MRI-only deployable).
"""

from __future__ import annotations

from typing import Any

import numpy as np


class UncertaintyEstimator:
    """Placeholder for MC dropout / ensembles / heteroscedastic heads / diffusion.

    Implementations must return a confidence or uncertainty volume aligned with
    sCT geometry, never a fabricated ground-truth error map.
    """

    def estimate(self, mr: np.ndarray, sct: np.ndarray, **kwargs: Any) -> np.ndarray:
        raise NotImplementedError(
            "Uncertainty estimation is future work. "
            "It is distinct from ground-truth-based spatial error heatmaps."
        )
