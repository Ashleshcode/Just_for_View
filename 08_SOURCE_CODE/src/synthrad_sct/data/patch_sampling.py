"""Deterministic patient-balanced native patch sampling (freeze §D).

Memory-bounded origin indexing (host-RAM repair):
- Eligible origins are represented as a compact CSR / row-count index.
- Uniform sampling uses global rank selection (row ∝ count, then x in row).
- Full ``(N,2)`` Python coordinate lists are not retained in the train sampler.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

from synthrad_sct.data.native_patch_augment import NativePatchAugmentor
from synthrad_sct.data.patch_padding import (
    DEFAULT_PATCH_SIZE,
    HALO,
    MIN_PATCH_BODY_FRACTION,
    extract_native_patch,
    legal_origin_bounds,
)

EXPERIMENT_SALT = 0x4E415450  # 'NATP'
DRAW_SALT = 0x44524157  # 'DRAW'
VALC_SALT = 0x56414C43  # 'VALC'
DRAWS_PER_EPOCH = 8750
N_TRAIN_PATIENTS = 110
N_QUOTA_80 = 60
N_QUOTA_79 = 50

# Bound how many compact slice indices stay resident in the epoch sampler.
DEFAULT_ORIGIN_INDEX_CACHE = 64


def stream_seed(base_seed: int = 42, salt: int = EXPERIMENT_SALT) -> int:
    return int(base_seed) ^ int(salt)


def epoch_rng(base_seed: int, epoch: int) -> np.random.Generator:
    ss = np.random.SeedSequence([stream_seed(base_seed), int(epoch), DRAW_SALT])
    return np.random.default_rng(ss)


def worker_seed(base_seed: int, epoch: int, worker_id: int) -> int:
    ss = np.random.SeedSequence([stream_seed(base_seed), int(epoch), int(worker_id), 0x574F524B])
    return int(ss.generate_state(1)[0])


def verify_train_slice_count(index_records: Sequence[dict[str, Any]], train_ids: Sequence[str]) -> int:
    allowed = set(train_ids)
    n = sum(1 for r in index_records if str(r["patient_id"]) in allowed)
    if n != DRAWS_PER_EPOCH:
        raise ValueError(
            f"frozen train retained-slice count must be {DRAWS_PER_EPOCH}, got {n}. "
            "Stop — do not silently change draws_per_epoch."
        )
    if len(set(train_ids)) != N_TRAIN_PATIENTS:
        raise ValueError(f"expected {N_TRAIN_PATIENTS} train patients, got {len(set(train_ids))}")
    return n


def build_epoch_patient_sequence(
    train_patient_ids: Sequence[str],
    epoch: int,
    *,
    base_seed: int = 42,
) -> tuple[list[str], dict[str, int]]:
    """Return length-8750 patient draw order and per-patient quotas."""
    p = sorted(str(x) for x in train_patient_ids)
    if len(p) != N_TRAIN_PATIENTS:
        raise ValueError(f"expected {N_TRAIN_PATIENTS} patients, got {len(p)}")
    rng = epoch_rng(base_seed, epoch)
    p_shuf = list(p)
    rng.shuffle(p_shuf)
    quota: dict[str, int] = {}
    for i, pid in enumerate(p_shuf):
        quota[pid] = 80 if i < N_QUOTA_80 else 79
    if sum(quota.values()) != DRAWS_PER_EPOCH:
        raise RuntimeError("quota sum != 8750")
    if sum(1 for v in quota.values() if v == 80) != N_QUOTA_80:
        raise RuntimeError("expected 60 patients with 80 draws")
    seq: list[str] = []
    for pid, n in quota.items():
        seq.extend([pid] * n)
    rng.shuffle(seq)
    if len(seq) != DRAWS_PER_EPOCH:
        raise RuntimeError("sequence length != 8750")
    return seq, quota


def _halo_padded_integral(body_slice: np.ndarray, *, halo: int) -> np.ndarray:
    """Inclusive prefix sums on a halo-padded binary body (int32)."""
    body = (np.asarray(body_slice) > 0).astype(np.int32, copy=False)
    padded = np.pad(body, ((halo, halo), (halo, halo)), mode="constant", constant_values=0)
    # cumsum promotes; cast back to int32 (counts fit comfortably for 256² windows).
    integ = padded.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    return integ


def _pref(integ: np.ndarray, r: int, c: int) -> int:
    """Sum of padded body in [0,r)×[0,c)."""
    if r <= 0 or c <= 0:
        return 0
    return int(integ[r - 1, c - 1])


def _window_sum_row(
    integ: np.ndarray,
    *,
    y_canvas: int,
    xs_canvas: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    """Body sums for fixed canvas row start ``y_canvas`` and many ``xs_canvas`` starts."""
    p = int(patch_size)
    # Vectorized inclusive-prefix window sums for one row of origins.
    y0 = int(y_canvas)
    y1 = y0 + p
    x0 = xs_canvas.astype(np.int64, copy=False)
    x1 = x0 + p

    def row_at(r: int, cols: np.ndarray) -> np.ndarray:
        if r <= 0:
            return np.zeros(cols.shape, dtype=np.int32)
        rr = r - 1
        out = np.zeros(cols.shape, dtype=np.int32)
        pos = cols > 0
        if np.any(pos):
            c_idx = np.minimum(cols[pos] - 1, integ.shape[1] - 1)
            out[pos] = integ[min(rr, integ.shape[0] - 1), c_idx]
        return out

    return row_at(y1, x1) - row_at(y0, x1) - row_at(y1, x0) + row_at(y0, x0)


@dataclass(frozen=True)
class EligibleOriginIndex:
    """Compact eligible-origin index for one body slice.

    Stores CSR-style native ``x0`` values grouped by native ``y0`` rows.
    Uniform sampling: draw rank ``r ∈ [0, total)``, map to ``(y0, x0)``.
    """

    y_min: int
    x_min: int
    n_y: int
    n_x: int
    row_counts: np.ndarray  # int32 (n_y,)
    row_ends: np.ndarray  # int64 (n_y,) inclusive cumsum of row_counts
    flat_x: np.ndarray  # int32 (total,) native x0 in row-major eligible order
    total: int
    patch_size: int = DEFAULT_PATCH_SIZE
    min_body_fraction: float = MIN_PATCH_BODY_FRACTION

    @property
    def denominator(self) -> int:
        return int(self.patch_size) * int(self.patch_size)

    def iter_origins(self) -> Iterator[tuple[int, int]]:
        if self.total <= 0:
            return
        offset = 0
        for iy in range(self.n_y):
            cnt = int(self.row_counts[iy])
            if cnt <= 0:
                continue
            y0 = int(self.y_min + iy)
            xs = self.flat_x[offset : offset + cnt]
            offset += cnt
            for x0 in xs:
                yield y0, int(x0)

    def to_list(self) -> list[tuple[int, int]]:
        return list(self.iter_origins())

    def sample(self, rng: np.random.Generator) -> tuple[int, int] | None:
        if self.total <= 0:
            return None
        r = int(rng.integers(0, self.total))
        iy = int(np.searchsorted(self.row_ends, r, side="right"))
        iy = max(0, min(iy, self.n_y - 1))
        start = 0 if iy == 0 else int(self.row_ends[iy - 1])
        local = r - start
        x0 = int(self.flat_x[start + local])
        y0 = int(self.y_min + iy)
        return y0, x0


def build_eligible_origin_index(
    body_slice: np.ndarray,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    halo: int = HALO,
    min_body_fraction: float = MIN_PATCH_BODY_FRACTION,
) -> EligibleOriginIndex:
    """Build a compact eligible-origin index (exact set vs exhaustive scan)."""
    h, w = int(body_slice.shape[0]), int(body_slice.shape[1])
    p = int(patch_size)
    ha = int(halo)
    (y_min, y_max), (x_min, x_max) = legal_origin_bounds(h, w, patch_size=p, halo=ha)
    n_y = int(y_max - y_min + 1)
    n_x = int(x_max - x_min + 1)
    need = float(min_body_fraction) * float(p * p)
    integ = _halo_padded_integral(body_slice, halo=ha)

    row_counts = np.zeros(n_y, dtype=np.int32)
    # First pass: counts only (bounded memory).
    xs_canvas = (np.arange(n_x, dtype=np.int32) + (x_min + ha)).astype(np.int32)
    for iy in range(n_y):
        y_canvas = int(y_min + iy + ha)
        sums = _window_sum_row(integ, y_canvas=y_canvas, xs_canvas=xs_canvas, patch_size=p)
        row_counts[iy] = int(np.count_nonzero(sums >= need))

    total = int(row_counts.sum())
    row_ends = np.cumsum(row_counts, dtype=np.int64)
    flat_x = np.empty(total, dtype=np.int32)
    # Second pass: fill CSR x0 values.
    if total > 0:
        start = 0
        for iy in range(n_y):
            cnt = int(row_counts[iy])
            if cnt <= 0:
                continue
            y_canvas = int(y_min + iy + ha)
            sums = _window_sum_row(integ, y_canvas=y_canvas, xs_canvas=xs_canvas, patch_size=p)
            elig = np.nonzero(sums >= need)[0]
            if int(elig.size) != cnt:
                raise RuntimeError("eligible count mismatch between passes")
            flat_x[start : start + cnt] = elig.astype(np.int32) + int(x_min)
            start += cnt

    return EligibleOriginIndex(
        y_min=int(y_min),
        x_min=int(x_min),
        n_y=n_y,
        n_x=n_x,
        row_counts=row_counts,
        row_ends=row_ends,
        flat_x=flat_x,
        total=total,
        patch_size=p,
        min_body_fraction=float(min_body_fraction),
    )


def legal_origins_for_slice(
    body_slice: np.ndarray,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    halo: int = HALO,
    min_body_fraction: float = MIN_PATCH_BODY_FRACTION,
) -> list[tuple[int, int]]:
    """All integer origins in §D.6.2 box with body_frac ≥ threshold.

    Convenience wrapper around :func:`build_eligible_origin_index`. Prefer the
    compact index + :meth:`EligibleOriginIndex.sample` in hot train paths.
    """
    return build_eligible_origin_index(
        body_slice,
        patch_size=patch_size,
        halo=halo,
        min_body_fraction=min_body_fraction,
    ).to_list()


def sample_uniform_origin(
    index: EligibleOriginIndex,
    rng: np.random.Generator,
) -> tuple[int, int] | None:
    """Uniform sample over eligible origins (exact)."""
    return index.sample(rng)


def exhaustive_eligible_origins_reference(
    body_slice: np.ndarray,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    halo: int = HALO,
    min_body_fraction: float = MIN_PATCH_BODY_FRACTION,
) -> list[tuple[int, int]]:
    """Slow O(HW) reference for tests — independent of CSR index code paths."""
    h, w = body_slice.shape
    p = int(patch_size)
    ha = int(halo)
    (y_min, y_max), (x_min, x_max) = legal_origin_bounds(h, w, patch_size=p, halo=ha)
    need = float(min_body_fraction) * float(p * p)
    body = (np.asarray(body_slice) > 0).astype(np.float64)
    out: list[tuple[int, int]] = []
    denom = float(p * p)
    assert abs(denom - 65536.0) < 1e-9 or p != 256
    for y0 in range(y_min, y_max + 1):
        for x0 in range(x_min, x_max + 1):
            # Extract body contribution with pad=0 outside FOV.
            y1, x1 = y0 + p, x0 + p
            ys0, ys1 = max(0, y0), min(h, y1)
            xs0, xs1 = max(0, x0), min(w, x1)
            if ys0 >= ys1 or xs0 >= xs1:
                s = 0.0
            else:
                s = float(body[ys0:ys1, xs0:xs1].sum())
            if s >= need:
                # Denominator is always P*P (pad contributes 0).
                assert abs(s / denom - s / (p * p)) < 1e-12
                out.append((int(y0), int(x0)))
    return out


def digest_draws(rows: Iterable[tuple[Any, ...]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(("|".join(str(x) for x in row) + "\n").encode("utf-8"))
    return h.hexdigest()[:16]


@dataclass
class PatchDraw:
    patient_id: str
    z: int
    y0: int
    x0: int
    body_frac: float
    padded: bool
    mr: np.ndarray | None = None
    ct: np.ndarray | None = None
    body_mask: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    n_aug_retries: int = 0
    aug_accepted: bool = True
    # Disk-backed epoch store slot (preferred for full 8750-draw epochs).
    store_path: str | None = None
    store_index: int = -1

    def arrays(
        self, store_mm: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.mr is not None and self.ct is not None and self.body_mask is not None and self.valid_mask is not None:
            return self.mr, self.ct, self.body_mask, self.valid_mask
        if self.store_path is None or self.store_index < 0:
            raise RuntimeError("PatchDraw has neither in-memory arrays nor a store slot")
        i = int(self.store_index)
        owns_mm = False
        mm = store_mm
        if mm is None:
            mm = np.load(self.store_path, mmap_mode="r")
            owns_mm = True
        try:
            # Always copy so memmap views cannot keep the file mapped on Windows.
            return (
                np.array(mm[i, 0], dtype=np.float32, copy=True),
                np.array(mm[i, 1], dtype=np.float32, copy=True),
                np.array(mm[i, 2], dtype=np.float32, copy=True),
                np.array(mm[i, 3], dtype=np.float32, copy=True),
            )
        finally:
            if owns_mm:
                # Close ephemeral per-call mapping.
                underlying = getattr(mm, "_mmap", None)
                if underlying is not None:
                    try:
                        underlying.close()
                    except Exception:  # noqa: BLE001
                        pass
                del mm


@dataclass
class EpochSamplerStats:
    n_draws: int = 0
    n_patients: int = 0
    n_origin_rejects: int = 0
    n_empty_origin_slices: int = 0
    n_aug_retries: int = 0
    n_aug_failures: int = 0
    n_redraws: int = 0
    rng_digest: str = ""
    quota: dict[str, int] = field(default_factory=dict)
    origin_index_cache_hits: int = 0
    origin_index_cache_misses: int = 0
    origin_index_cache_evictions: int = 0
    draw_store_path: str | None = None


class _OriginIndexLRU:
    def __init__(self, capacity: int = DEFAULT_ORIGIN_INDEX_CACHE):
        self.capacity = max(1, int(capacity))
        self._cache: OrderedDict[tuple[str, int], EligibleOriginIndex] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get_or_build(self, key: tuple[str, int], builder: Callable[[], EligibleOriginIndex]) -> EligibleOriginIndex:
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self.misses += 1
        idx = builder()
        self._cache[key] = idx
        self._cache.move_to_end(key)
        while len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
            self.evictions += 1
        return idx


class NativePatchEpochSampler:
    """Build one epoch of 8750 patch draws from a volume getter."""

    def __init__(
        self,
        *,
        train_patient_ids: Sequence[str],
        get_volume: Callable[[str], Any],
        base_seed: int = 42,
        augmentation: dict[str, Any] | None = None,
        forbidden_ids: set[str] | None = None,
        max_slice_retries: int = 32,
        max_redraws: int = 64,
        origin_index_cache_size: int = DEFAULT_ORIGIN_INDEX_CACHE,
        draw_store_dir: str | Path | None = None,
        keep_arrays_in_memory: bool = False,
    ):
        self.train_ids = sorted(str(x) for x in train_patient_ids)
        self.train_id_set = set(self.train_ids)
        self.get_volume = get_volume
        self.base_seed = int(base_seed)
        self.aug_cfg = augmentation or {"enabled": False}
        self.forbidden_ids = set(forbidden_ids or ())
        self.max_slice_retries = int(max_slice_retries)
        self.max_redraws = int(max_redraws)
        self.origin_index_cache_size = int(origin_index_cache_size)
        self.draw_store_dir = Path(draw_store_dir) if draw_store_dir is not None else None
        self.keep_arrays_in_memory = bool(keep_arrays_in_memory)
        overlap = self.train_id_set & self.forbidden_ids
        if overlap:
            raise ValueError(f"train IDs overlap forbidden val/test: {sorted(overlap)[:5]}")

    def sample_epoch(
        self, epoch: int, *, max_draws: int | None = None
    ) -> tuple[list[PatchDraw], EpochSamplerStats]:
        seq, quota = build_epoch_patient_sequence(self.train_ids, epoch, base_seed=self.base_seed)
        if max_draws is not None:
            seq = seq[: int(max_draws)]
        rng = epoch_rng(self.base_seed, epoch)
        aug = NativePatchAugmentor(self.aug_cfg, rng=rng)
        draws: list[PatchDraw] = []
        digest_rows: list[tuple[Any, ...]] = []
        stats = EpochSamplerStats(quota=dict(quota))
        origin_lru = _OriginIndexLRU(self.origin_index_cache_size)

        n_expected = len(seq)
        store_path: Path | None = None
        store: np.memmap | None = None
        if not self.keep_arrays_in_memory and n_expected > 0:
            from synthrad_sct.training.epoch_draw_store_lifecycle import (
                close_memmap,
                create_write_memmap,
                draw_store_path,
            )

            store_dir = self.draw_store_dir or Path(tempfile.mkdtemp(prefix="native_patch_epoch_"))
            store_dir = Path(store_dir)
            store_dir.mkdir(parents=True, exist_ok=True)
            store_path = draw_store_path(store_dir, epoch)
            # create_write_memmap refuses if any prior *_draws.npy remains.
            store = create_write_memmap(store_path, n_expected)

        def origins_index(pid: str, z: int, body_zyx: np.ndarray) -> EligibleOriginIndex:
            key = (pid, int(z))

            def _build() -> EligibleOriginIndex:
                # Copy one slice to detach from memmap before integral work.
                return build_eligible_origin_index(np.asarray(body_zyx[int(z)]))

            return origin_lru.get_or_build(key, _build)

        try:
            i = 0
            while i < len(seq):
                pid = seq[i]
                if pid in self.forbidden_ids or pid not in self.train_id_set:
                    raise RuntimeError(f"illegal patient in train sampler: {pid}")
                vol = self.get_volume(pid)
                retained = list(vol.retained_indices)
                if not retained:
                    raise RuntimeError(f"patient {pid} has no retained slices")
                accepted = False
                for _slice_try in range(self.max_slice_retries):
                    z = int(retained[int(rng.integers(0, len(retained)))])
                    index = origins_index(pid, z, vol.mask)
                    if index.total <= 0:
                        stats.n_empty_origin_slices += 1
                        continue
                    sampled = sample_uniform_origin(index, rng)
                    if sampled is None:
                        stats.n_empty_origin_slices += 1
                        continue
                    y0, x0 = sampled
                    extracted = extract_native_patch(
                        np.asarray(vol.mr[z]),
                        np.asarray(vol.ct[z]),
                        np.asarray(vol.mask[z]),
                        (y0, x0),
                    )
                    aug_out = aug(
                        extracted["mr"],
                        extracted["ct"],
                        extracted["body_mask"],
                        extracted["valid_mask"],
                    )
                    stats.n_aug_retries += int(aug_out["n_retries"])
                    if not aug_out["accepted"]:
                        stats.n_aug_failures += 1
                        continue
                    padded = bool(np.any(aug_out["valid_mask"] < 0.5))
                    slot = len(draws)
                    if store is not None and store_path is not None:
                        store[slot, 0] = aug_out["mr"]
                        store[slot, 1] = aug_out["ct"]
                        store[slot, 2] = aug_out["body_mask"]
                        store[slot, 3] = aug_out["valid_mask"]
                        draw = PatchDraw(
                            patient_id=pid,
                            z=z,
                            y0=int(y0),
                            x0=int(x0),
                            body_frac=float(aug_out["body_frac"]),
                            padded=padded,
                            n_aug_retries=int(aug_out["n_retries"]),
                            aug_accepted=True,
                            store_path=str(store_path),
                            store_index=slot,
                        )
                    else:
                        draw = PatchDraw(
                            patient_id=pid,
                            z=z,
                            y0=int(y0),
                            x0=int(x0),
                            body_frac=float(aug_out["body_frac"]),
                            padded=padded,
                            mr=np.asarray(aug_out["mr"], dtype=np.float32),
                            ct=np.asarray(aug_out["ct"], dtype=np.float32),
                            body_mask=np.asarray(aug_out["body_mask"], dtype=np.float32),
                            valid_mask=np.asarray(aug_out["valid_mask"], dtype=np.float32),
                            n_aug_retries=int(aug_out["n_retries"]),
                            aug_accepted=True,
                        )
                    draws.append(draw)
                    digest_rows.append((pid, z, y0, x0))
                    accepted = True
                    break
                if not accepted:
                    stats.n_redraws += 1
                    if stats.n_redraws > self.max_redraws:
                        raise RuntimeError(
                            f"epoch {epoch}: exceeded max_redraws while sampling patient {pid}"
                        )
                    continue
                i += 1
        finally:
            if store is not None:
                # Writer handle must be closed before readers open on Windows.
                # On failure the incomplete .npy file is retained by design.
                close_memmap(store)
                store = None

        stats.n_draws = len(draws)
        stats.n_patients = len({d.patient_id for d in draws})
        stats.rng_digest = digest_draws(digest_rows)
        stats.origin_index_cache_hits = origin_lru.hits
        stats.origin_index_cache_misses = origin_lru.misses
        stats.origin_index_cache_evictions = origin_lru.evictions
        stats.draw_store_path = str(store_path) if store_path is not None else None
        expected = len(seq)
        if stats.n_draws != expected:
            raise RuntimeError(f"expected {expected} draws, got {stats.n_draws}")
        return draws, stats


def write_quota_assignment(path: str | Path, epoch: int, quota: dict[str, int], digest: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "n_patients_80": sum(1 for v in quota.values() if v == 80),
        "n_patients_79": sum(1 for v in quota.values() if v == 79),
        "quota": quota,
        "rng_digest": digest,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
