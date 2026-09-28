"""TeraChem's atom-centered DFT quadratures (terachem/gridbox/src/gridpoint/gridpoint.cpp)."""

from ..basis import Shells
from ..data import atomic_radius, atomic_row
from ..system import System
from ..units import Bohr
from ..typing import NDArrayf64, NDArrayInt

import numpy as np

from itertools import chain


# Indexed by atomic row (H-He, Li-Ne, Na-Ar, K-Kr, Rb-) and grid type.
# fmt: off
_RADIAL_COUNT = [
    [30, 50, 75, 85, 100, 140],
    [30, 50, 75, 85, 100, 140],
    [45, 75, 95, 110, 125, 175],
    [75, 95, 110, 130, 160, 210],
    [105, 130, 155, 180, 205, 235],
]
_PRUNE_BOUNDS = [
    [0.25, 0.5, 0.9, 4.5],
    [0.1667, 0.5, 0.8, 4.5],
    [0.1, 0.4, 0.7, 2.5],
    [0.0, 0.0, 1.0e10, 0.0],
    [0.0, 0.0, 1.0e10, 0.0],
]
_XCOARSE_L = [17, 17, 21, 25, 31]
_ANGULAR_OFFSET = [0, 6, 12, 18, 30, 42]
_PRUNE_SHIFT = [[26, 18, 12, 0, 12]] * 2 + [[36, 24, 12, 0, 12]] * 3
_PRUNE_FACTOR = [0.1, 0.4, 0.6, 1.0, 0.6]
_LEBEDEV_ODD = [6, 6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350]
_LEBEDEV_6M5 = {5: 434, 6: 590, 7: 770, 8: 974, 9: 1202, 10: 1454, 11: 1730, 12: 2030}
# fmt: on


type AtomQuadrature = tuple[NDArrayf64, NDArrayf64, NDArrayInt]


def atom_quadratures(
    mol: System, shells_by_angmom: Shells, grid_type: int = 1, pruning: bool = True
) -> list[AtomQuadrature]:
    """Per-atom quadratures of the GridBox's DFT grid, geometry-independent,
    before placement on atoms, Becke partitioning and weight screening.

    Radial nodes r (Bohr), weights w and Lebedev sizes n of each atom.
    ∫ f d³r ≈ Σᵢ wᵢ Σⱼ ωⱼ f(rᵢ Ωⱼ) with Lebedev weights Σⱼ ωⱼ = 4π.
    """
    radii = np.asarray(atomic_radius[mol.atm_names], dtype=np.float64) / Bohr
    rows = atomic_row[mol.atm_names]
    min_exps = compute_min_exps(len(mol.atm_names), shells_by_angmom)
    return [
        _atom_quadrature(radius, row, min_exp, grid_type, pruning)
        for radius, row, min_exp in zip(radii.tolist(), rows, min_exps.tolist())
    ]


def compute_min_exps(natoms: int, shells_by_angmom: Shells) -> NDArrayf64:
    """Most diffuse primitive exponent on each atom; it sets the radial extent."""
    min_exps = np.full(natoms, np.inf, dtype=np.float64)
    for atom_idx, alpha, _ in chain.from_iterable(shells_by_angmom):
        min_exps[atom_idx] = min(min_exps[atom_idx], np.min(alpha))
    if not np.all(np.isfinite(min_exps)):
        raise RuntimeError("Failed to build per-atom minimum exponents from AO shells")
    return min_exps


def _atom_quadrature(
    radius: float, row: int, min_exp: float, grid_type: int, pruning: bool = True
) -> AtomQuadrature:
    nr = _RADIAL_COUNT[row][grid_type]
    l = _XCOARSE_L[row] + _ANGULAR_OFFSET[grid_type]
    prune = zip(_PRUNE_SHIFT[row], _PRUNE_FACTOR) if pruning else [(0, 1.0)]
    angular = [_lebedev_points(max(l - s, int(l * f + 0.5))) for s, f in prune]
    # Murray-Handy-Laming; GridBox's zero-weight r = 0 node is omitted.
    q = np.arange(1, nr) / nr
    x = (q / (1 - q)) ** 2
    r = radius * x
    w = 2 * radius * q / (1 - q) ** 3 * r**2 / nr
    bounds = _PRUNE_BOUNDS[row][: len(angular) - 1] + [np.inf]
    region = (x[:, None] < np.array(bounds)).argmax(axis=1)
    beyond = r * r > 50 / min_exp
    n = beyond.argmax() if beyond.any() else len(r)
    return r[:n], w[:n], np.array(angular)[region[:n]]


def _lebedev_points(l: int) -> int:
    """Smallest Lebedev grid exact through angular momentum l"""
    if l <= 31:
        return _LEBEDEV_ODD[max(l, 1) // 2]
    return _LEBEDEV_6M5[-(-(l - 5) // 6)]
