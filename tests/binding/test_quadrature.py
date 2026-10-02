from terachem_box import gridbox
from terachem_util.basis import BasisInfo
from terachem_util.context import use
from terachem_util.grid import atom_quadratures, build_dft_grid
from terachem_util.system import System

import numpy as np
import pytest


# One atom per row, far enough apart that no point loses its Becke weight.
MOL = System.from_str(
    "\n".join(f"{e} {1000 * i} 0 0" for i, e in enumerate(["H", "O", "Cl", "Br", "I"])),
    unit="Bohr",
)


@pytest.mark.parametrize("pruning", [True, False])
@pytest.mark.parametrize("grid_type", [1, 2, 5])
def test_atom_quadratures_match_gridbox(grid_type, pruning):
    shells = BasisInfo.from_basis_file("def2-svp", MOL.atm_names).shells_by_angmom
    with use(gridbox):
        grid = build_dft_grid(MOL, shells, grid_type, w_thre=1e-300, pruning=pruning)
    expected = atom_quadratures(MOL, shells, grid_type, pruning)
    for atom, (r, w, n) in enumerate(expected):
        on = grid.centers == atom
        radius = np.linalg.norm(grid.point_xyz[on] - MOL.geometry[atom], axis=1)
        _, shell = np.unique(radius.round(8), return_inverse=True)
        count = np.bincount(shell)
        np.testing.assert_array_equal(count, n)
        np.testing.assert_allclose(
            np.bincount(shell, radius) / count, r, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.bincount(shell, grid.w_fixed[on]) / (4 * np.pi), w, rtol=1e-12
        )
