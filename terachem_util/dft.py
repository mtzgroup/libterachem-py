from terachem import dftbox, gridbox

from .system import System, PeriodicSystem
from .data import atomic_row, atomic_radius
from .units import Bohr
from .typing import NDArrayf64

import numpy as np

from itertools import chain
import logging

logger = logging.getLogger(__name__)


def setup_grid(
    mol: System,
    shells_by_angmom: list[list[tuple[int, NDArrayf64, NDArrayf64]]],
    grid_type: int = 1,
    w_thre: float = 1e-15,
) -> None:
    natoms = len(mol.atm_names)
    atom_xyz = mol.geometry
    atom_radius = np.array(atomic_radius[mol.atm_names]) / Bohr
    min_exps = np.full(natoms, np.inf)
    for i, alpha, _ in chain.from_iterable(shells_by_angmom):
        min_exps[i] = min(min_exps[i], np.min(alpha))

    n_points = gridbox.generate_molecular_grid_points(
        natoms=natoms,
        atom_xyz=atom_xyz,
        atom_radius=atom_radius,
        rows=np.array(atomic_row[mol.atm_names]),
        min_exps=min_exps,
        grid_type=grid_type,
        pruning=True,
        precision=1,
        w_thre=w_thre,
    )
    logger.info(f"DFT grid points: {n_points} ({n_points // natoms} points/atom)")

    point_xyz = np.empty((n_points, 3))
    w_fixed = np.empty(n_points)
    cntr = np.empty(n_points, dtype=np.int32)
    gridbox.get_molecular_grid_points(point_xyz, w_fixed, cntr)

    if isinstance(mol, PeriodicSystem):
        from terachem import periodicbox

        init_molecular_grid = periodicbox.init_atom_centered_grid
    else:
        init_molecular_grid = gridbox.init_molecular_grid
    init_molecular_grid(
        n_points, point_xyz, w_fixed, cntr, natoms, atom_xyz, atom_radius
    )


type FunctionalSpec = tuple[str, float] | tuple[str, float, float]


def setup_functionals(*functionals: FunctionalSpec):
    """Set up functionals with weights and (optional) omegas for DFTBox."""
    fxnl, weights, params = [], [], []
    for fx, w, *p in functionals:
        fxnl.append(fx)
        weights.append(w)
        params.append(p[0] if p else np.nan)
    weights = np.array(weights, dtype=np.float64)
    params = np.array(params, dtype=np.float64)
    dftbox.init_functional(len(fxnl), fxnl, weights, params)


def setup_functionals_libxc():
    raise NotImplementedError("TODO: Implement libxc functional initialization")
