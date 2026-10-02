from .gridbox import MolecularGridIntegrator
from .periodicbox import PeriodicGridIntegrator
from .protocol import GridIntegrator
from ..protocol import IntOptions
from ...basis import Shells
from ...system import System, PeriodicSystem
from ...grid import build_dft_grid

import logging

logger = logging.getLogger(__name__)


def setup_grid(
    mol: System, shells_by_angmom: Shells, opts: IntOptions
) -> GridIntegrator:
    grid = build_dft_grid(mol, shells_by_angmom, opts.grid_type, opts.w_thre)
    logger.info(
        f"DFT grid points: {grid.n_points} ({grid.n_points // grid.natoms} points/atom)"
    )

    if isinstance(mol, PeriodicSystem):
        from terachem_box import periodicbox

        periodicbox.init_atom_centered_grid(
            grid.n_points,
            grid.point_xyz,
            grid.w_fixed,
            grid.centers,
            grid.natoms,
            grid.atom_xyz,
            grid.atom_radius,
        )
        return PeriodicGridIntegrator(opts)
    else:
        from terachem_box import gridbox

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
        return MolecularGridIntegrator(opts)
