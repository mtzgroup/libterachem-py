from .basis import BasisInfo, Shells
from .context import use, require_single_gpu
from .system import System
from .typing import NDArrayf64
from terachem.types.thcfitbox import THCFitBoxParams

import numpy as np

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .grid import MolecularGrid


type GridBuilder = Callable[[System, Shells], MolecularGrid]


def dft_grid(
    grid_type: int = 0, w_thre: float = 1e-11, pruning: bool = True
) -> GridBuilder:
    """A `GridBuilder` producing a standard DFT quadrature grid."""
    from .grid import build_dft_grid

    return lambda mol, shells: build_dft_grid(
        mol, shells, grid_type, w_thre, pruning, preserve_order=True
    )


def rdvr_grid(
    grid_name: str,
    grid_type: int = 0,
    w_thre: float = 1e-11,
    grid_dir: str | None = None,
) -> GridBuilder:
    """A `GridBuilder` reading a radial-DVR grid from file."""
    from .grid import build_thc_grid

    return lambda mol, _shells: build_thc_grid(
        mol, grid_type, grid_name, grid_dir, w_thre
    )


def thcfit_default_params() -> THCFitBoxParams:
    params = THCFitBoxParams()
    params.set_defaults()
    return params


def fit_thc(
    system: System,
    bi: BasisInfo,
    grid: GridBuilder,
    params: THCFitBoxParams,
    *,
    pq_thre: float,
) -> tuple[NDArrayf64, NDArrayf64]:
    """Fit THC tensors X (npt x nao) and Z (npt x npt) for the current geometry."""
    from terachem import thcfitbox, gridbox

    require_single_gpu("THC fitting")
    with use(thcfitbox, gridbox):
        g = grid(system, bi.shells_by_angmom)
        npt = thcfitbox.init_and_prune(
            g.n_points,
            g.point_xyz,
            g.w_fixed,
            g.centers,
            g.becke_weights,
            g.natoms,
            g.atom_xyz,
            g.atom_radius,
            params,
        )
        x = np.zeros((npt, bi.nao_cart))
        thcfitbox.build_x(x)
        z = np.zeros((npt, npt))
        thcfitbox.build_z(params, pq_thre, 0.0, z)
    return x, z
