from terachem import dftbox, gridbox

from .grid import build_dft_grid
from .system import System, PeriodicSystem
from .typing import NDArrayf64

import numpy as np
import logging

logger = logging.getLogger(__name__)


def setup_grid(
    mol: System,
    shells_by_angmom: list[list[tuple[int, NDArrayf64, NDArrayf64]]],
    grid_type: int = 1,
    w_thre: float = 1e-15,
) -> None:
    grid = build_dft_grid(mol, shells_by_angmom, grid_type, w_thre)
    logger.info(
        f"DFT grid points: {grid.n_points} ({grid.n_points // grid.natoms} points/atom)"
    )

    if isinstance(mol, PeriodicSystem):
        from terachem import periodicbox

        periodicbox.init_atom_centered_grid(
            grid.n_points,
            grid.point_xyz,
            grid.w_fixed,
            grid.centers,
            grid.natoms,
            grid.atom_xyz,
            grid.atom_radius,
        )
    else:
        gridbox.init_molecular_grid(
            grid.n_points,
            grid.point_xyz,
            grid.w_fixed,
            grid.becke_weights,
            grid.centers,
            grid.natoms,
            grid.atom_xyz,
            grid.atom_radius,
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


type LibxcSpec = tuple[int, float] | tuple[int, float, float, float]
"""(libxc_id, fraction) | (libxc_id, fraction, omega, beta)"""


def setup_functionals_libxc(
    *functionals: LibxcSpec,
    polarized: bool,
    contains_mgga: bool = False,
    pcm_epsilon: float = 0.0,
    pcm_alpha: float = 0.0,
) -> None:
    """Set up libXC functionals for DFTBox."""
    ids, fractions, omegas, betas = [], [], [], []
    for fid, frac, *rs in functionals:
        ids.append(fid)
        fractions.append(frac)
        omegas.append(rs[0] if rs else 0.0)
        betas.append(rs[1] if len(rs) > 1 else 0.0)
    dftbox.libxc_init_functional(
        len(ids),
        2 if polarized else 1,  # XC_UNPOLARIZED == 1, XC_POLARIZED == 2
        np.array(ids, dtype=np.int32),
        np.array(fractions, dtype=np.float64),
        np.array(omegas, dtype=np.float64),
        np.array(betas, dtype=np.float64),
        contains_mgga,
        pcm_epsilon,
        pcm_alpha,
    )
