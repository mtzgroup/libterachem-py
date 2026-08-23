from .gridbox import MolecularGridIntegrator
from .periodicbox import PeriodicGridIntegrator
from .protocol import GridIntegrator
from ...system import System, PeriodicSystem
from ...integral import IntOptions
from ...typing import NDArrayf64
from ..build import build_dft_grid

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
        from terachem import gridbox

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


def grid_integrator(opts: IntOptions, periodic: bool) -> GridIntegrator:
    if periodic:
        return PeriodicGridIntegrator(opts)
    else:
        return MolecularGridIntegrator(opts)
