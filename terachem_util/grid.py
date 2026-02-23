"""Molecular grid types and builders (DFT and THC)."""

import os
from itertools import chain
from pathlib import Path

import numpy as np
from attrs import frozen
from terachem import gridbox

from .data import atomic_radius, atomic_row
from .system import System
from .typing import NDArrayf64
from .units import Bohr


@frozen
class MolecularGrid:
    """Shared grid type for DFT and THC. becke_weights: optional for DFT (Becke weights); always set for THC (THC weights)."""

    n_points: int
    point_xyz: NDArrayf64
    w_fixed: NDArrayf64
    centers: np.ndarray
    natoms: int
    atom_xyz: NDArrayf64
    atom_radius: NDArrayf64
    becke_weights: NDArrayf64 | None = None


def _compute_min_exps(
    natoms: int,
    shells_by_angmom: list[list[tuple[int, NDArrayf64, NDArrayf64]]],
) -> NDArrayf64:
    min_exps = np.full(natoms, np.inf, dtype=np.float64)
    for atom_idx, alpha, _ in chain.from_iterable(shells_by_angmom):
        min_exps[atom_idx] = min(min_exps[atom_idx], np.min(alpha))
    if np.any(~np.isfinite(min_exps)):
        raise RuntimeError("Failed to build per-atom minimum exponents from AO shells")
    return min_exps


def build_dft_grid(
    mol: System,
    shells_by_angmom: list[list[tuple[int, NDArrayf64, NDArrayf64]]],
    grid_type: int = 1,
    w_thre: float = 1e-11,
    precision: int = 1,
    pruning: bool = True,
    preserve_order: bool = False,
    include_becke_weights: bool = False,
) -> MolecularGrid:
    natoms = len(mol.atm_names)
    atom_xyz = np.asarray(mol.geometry, dtype=np.float64)
    atom_radius = np.asarray(atomic_radius[mol.atm_names], dtype=np.float64) / Bohr
    rows = np.asarray(atomic_row[mol.atm_names], dtype=np.int32)
    min_exps = _compute_min_exps(natoms, shells_by_angmom)

    n_points = gridbox.generate_molecular_grid_points(
        natoms=natoms,
        atom_xyz=atom_xyz,
        atom_radius=atom_radius,
        rows=rows,
        min_exps=min_exps,
        grid_type=grid_type,
        pruning=pruning,
        precision=precision,
        w_thre=w_thre,
        preserve_order=preserve_order,
    )

    point_xyz = np.empty((n_points, 3), dtype=np.float64, order="C")
    w_fixed = np.empty(n_points, dtype=np.float64)
    centers = np.empty(n_points, dtype=np.int32)

    becke_weights = None
    if include_becke_weights:
        becke_weights = np.empty(n_points, dtype=np.float64)
        gridbox.get_grid_points_with_weights(point_xyz, w_fixed, becke_weights, centers)
    else:
        gridbox.get_grid_points(point_xyz, w_fixed, centers)

    return MolecularGrid(
        n_points=n_points,
        point_xyz=point_xyz,
        w_fixed=w_fixed,
        centers=centers,
        natoms=natoms,
        atom_xyz=atom_xyz,
        atom_radius=atom_radius,
        becke_weights=becke_weights,
    )


def build_thc_grid(
    mol: System,
    grid_type: int,
    grid_name: str,
    grid_dir: str | None = None,
    w_thre: float = 1e-11,
    precision: int = 1,
    rotation: NDArrayf64 | None = None,
    apply_quarter_power: bool = True,
) -> MolecularGrid:
    natoms = len(mol.atm_names)
    atom_xyz = np.asarray(mol.geometry, dtype=np.float64)
    atom_radius = np.asarray(atomic_radius[mol.atm_names], dtype=np.float64) / Bohr
    atom_z = np.asarray(mol.charges, dtype=np.int32)

    if grid_dir is None:
        default_grid_dir = Path(__file__).resolve().parents[2] / "build"
        grid_dir = os.environ.get("TeraChem", str(default_grid_dir))
    if rotation is None:
        rotation = np.eye(3, dtype=np.float64).reshape(-1)

    n_points = gridbox.generate_thc_grid_from_file(
        grid_type,
        grid_dir,
        grid_name,
        natoms,
        atom_xyz,
        atom_radius,
        atom_z,
        np.asarray(rotation, dtype=np.float64),
        precision,
        w_thre,
    )
    if n_points <= 0:
        raise RuntimeError(f"generate_thc_grid_from_file failed (returned {n_points})")

    point_xyz = np.empty((n_points, 3), dtype=np.float64, order="C")
    w_fixed = np.empty(n_points, dtype=np.float64)
    becke_weights = np.empty(n_points, dtype=np.float64)
    centers = np.empty(n_points, dtype=np.int32)
    gridbox.get_grid_points_with_weights(point_xyz, w_fixed, becke_weights, centers)

    if apply_quarter_power and grid_type != 3:
        becke_weights = np.power(becke_weights, 0.25)

    return MolecularGrid(
        n_points=n_points,
        point_xyz=point_xyz,
        w_fixed=w_fixed,
        centers=centers,
        natoms=natoms,
        atom_xyz=atom_xyz,
        atom_radius=atom_radius,
        becke_weights=becke_weights,
    )
