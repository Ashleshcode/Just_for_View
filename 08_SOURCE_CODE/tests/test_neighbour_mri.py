"""Unit tests for retained-slice neighbour indexing (no medical volumes)."""

from __future__ import annotations

import pytest

from synthrad_sct.data.neighbour_mri import (
    NeighbourIndexError,
    neighbour_offsets,
    resolve_neighbour_z,
)


def test_interior_neighbours():
    retained = [10, 11, 12, 13, 14]
    assert resolve_neighbour_z(12, -1, retained) == 11
    assert resolve_neighbour_z(12, 0, retained) == 12
    assert resolve_neighbour_z(12, 1, retained) == 13


def test_edge_replication():
    retained = [5, 6, 7]
    assert resolve_neighbour_z(5, -1, retained) == 5
    assert resolve_neighbour_z(7, 1, retained) == 7
    assert resolve_neighbour_z(5, 0, retained) == 5


def test_internal_gap_raises():
    retained = [1, 2, 4, 5]  # missing 3
    with pytest.raises(NeighbourIndexError, match="internal gap"):
        resolve_neighbour_z(2, 1, retained)


def test_empty_and_invalid_inputs():
    with pytest.raises(NeighbourIndexError, match="empty"):
        resolve_neighbour_z(0, 0, [])
    with pytest.raises(NeighbourIndexError, match="not in retained"):
        resolve_neighbour_z(9, 0, [1, 2, 3])
    with pytest.raises(NeighbourIndexError, match="integers"):
        resolve_neighbour_z("a", 0, [1, 2])  # type: ignore[arg-type]


def test_neighbour_offsets():
    assert neighbour_offsets(0) == (0,)
    assert neighbour_offsets(1) == (-1, 0, 1)
    with pytest.raises(NeighbourIndexError):
        neighbour_offsets(-1)
