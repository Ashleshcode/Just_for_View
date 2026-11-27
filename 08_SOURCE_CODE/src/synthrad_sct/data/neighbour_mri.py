"""Retained-slice neighbour indexing for 2.5D MRI stacks.

Lookup is always by absolute axial index within one patient's retained set.
Never use global DataLoader / dataset-list positions to find neighbours.
"""

from __future__ import annotations

from collections.abc import Sequence


class NeighbourIndexError(ValueError):
    """Invalid neighbour resolution (empty set, gap, or bad arguments)."""


def resolve_neighbour_z(z_center: int, delta: int, retained_zs: Sequence[int]) -> int:
    """Resolve a neighbour axial index under retained-only edge replication.

    Parameters
    ----------
    z_center:
        Central retained slice index (the prediction target plane).
    delta:
        Integer offset relative to ``z_center`` (e.g. ``-1``, ``0``, ``+1``).
    retained_zs:
        Retained axial indices for **one** patient/volume. Order does not matter.

    Returns
    -------
    int
        ``z_center + delta`` when that index is retained; otherwise the nearest
        retained edge when the request lies **outside** ``[min, max]`` of the
        retained set (edge replication).

    Raises
    ------
    NeighbourIndexError
        Empty retained list, non-integer-like inputs, ``z_center`` not retained,
        or an **internal gap** (requested index lies strictly between min and max
        retained but is itself missing).
    """
    try:
        z_c = int(z_center)
        d = int(delta)
    except (TypeError, ValueError) as exc:
        raise NeighbourIndexError(
            f"z_center and delta must be integers, got {z_center!r}, {delta!r}"
        ) from exc

    if not retained_zs:
        raise NeighbourIndexError("retained_zs is empty; cannot resolve neighbours")

    retained = sorted({int(z) for z in retained_zs})
    retained_set = set(retained)
    if z_c not in retained_set:
        raise NeighbourIndexError(
            f"z_center={z_c} is not in retained set "
            f"(span [{retained[0]}, {retained[-1]}], n={len(retained)})"
        )

    want = z_c + d
    if want in retained_set:
        return want

    z_min, z_max = retained[0], retained[-1]
    if want < z_min:
        return z_min
    if want > z_max:
        return z_max

    raise NeighbourIndexError(
        f"unexpected internal gap: requested z={want} (center={z_c}, delta={d}) "
        f"is missing from retained indices spanning [{z_min}, {z_max}] "
        f"(n_retained={len(retained)}). Refusing to invent a non-adjacent slice."
    )


def neighbour_offsets(radius: int) -> tuple[int, ...]:
    """Return channel offsets for a symmetric stack, e.g. radius 1 → (-1, 0, 1)."""
    try:
        r = int(radius)
    except (TypeError, ValueError) as exc:
        raise NeighbourIndexError(f"radius must be an integer, got {radius!r}") from exc
    if r < 0:
        raise NeighbourIndexError(f"radius must be >= 0, got {r}")
    return tuple(range(-r, r + 1))
