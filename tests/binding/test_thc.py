"""
THC X/Z tests: property checks (shape, symmetry, Frobenius norm, trace), npoints, and optional ref scalars.

Grid scenarios: grid_from_dft (thc_dft_grid), grid_from_thc_rdvr_file, grid_from_dft_pruned.
Z is tested for both 2c/3c THC methods via THCFitBoxMethod enum values. No full-matrix refs;
we compare Fro norm + trace(Z).
"""

from contextlib import contextmanager

import numpy as np
import pytest

from terachem_box import gridbox, thcfitbox
from terachem_box.types.thcfitbox import (
    THCFitBoxGridPruneMode,
    THCFitBoxMethod,
    THCFitBoxParams,
    THCFitBoxZSolver,
)
from terachem_util.context import use
from terachem_util.grid import build_dft_grid, build_thc_grid
from terachem_util.integral import use_integral, IntOptions
from terachem_util.system import System
from terachem_util.basis import BasisInfo

PQ_THRE = 1.0e-13
W_THRE = 1e-11  # Becke weight threshold for grid generation
DFT_GRID_TYPE = 0  # SG-0 grid for DFT
THC_GRID_TYPE = 0  # Radial discrete variable representation (RDVR) grid for THC
THC_GRID_NAME = "cc-pvdz-rdvr3"  # Name of the grid file

MOLECULE = """
    O       99.814000000   100.835000000   101.232000000
    H       99.329200000    99.976800000   101.063000000
    H       99.151600000   101.561000000   101.414000000
"""

# prep_key: which context manager to use. set_params_x/z apply before init (pruned cases only).
# X cases: (prep_key, ref_npoints, ref_x_fro). Z cases: (prep_key, z_method, ref_npoints, ref_z_fro, ref_z_trace).
# fmt: off
THC_X_CASES = dict(
    grid_from_dft=(
        "dft", 
        3164, 25, 
        13.261440990014364
    ),
    grid_from_thc_rdvr_file=(
        "thc_rdvr", 
        219, 25, 
        7.937294098186498
    ),
    grid_from_dft_pruned=(
        "dft_pruned", 
        249, 25, 
        5.698569310104276
    ),  # 3c pruning is used for X by default
)

THC_Z_CASES = dict(
    grid_from_dft_z_2c=(
        "dft", THCFitBoxMethod.PLAIN_LSAO_2C, 
        3164, 
        98.82480353718569, 
        275.22423514261834
    ),
    grid_from_dft_z_3c=(
        "dft", 
        THCFitBoxMethod.PLAIN_LSAO_3C, 
        3164, 
        136.9849107070047, 
        369.75772563610906
    ),
    grid_from_thc_rdvr_file_z_2c=(
        "thc_rdvr", 
        THCFitBoxMethod.PLAIN_LSAO_2C, 
        219, 
        2308775.289552874, 
        2327599.0547386548
    ),
    grid_from_thc_rdvr_file_z_3c=(
        "thc_rdvr", 
        THCFitBoxMethod.PLAIN_LSAO_3C, 
        219, 
        1872437.572799231, 
        2957611.3499350008
    ),
    grid_from_dft_pruned_z_2c=(
        "dft_pruned", 
        THCFitBoxMethod.PLAIN_LSAO_2C, 
        310, 
        1206.434754877596, 
        2552.133678263488
    ),
    grid_from_dft_pruned_z_3c=(
        "dft_pruned", 
        THCFitBoxMethod.PLAIN_LSAO_3C, 
        249, 
        11954.414504082219, 
        18655.647212438405
    ),
)
# fmt: on


def _reference_params() -> THCFitBoxParams:
    """Old default params"""
    params = THCFitBoxParams()
    params.set_defaults()
    params.GridPruneMode = THCFitBoxGridPruneMode.NONE
    params.GridPruneCholeskyPanelSize = 1
    params.GridPruneLocalCholeskyPreprune = 0
    params.ZSolver = THCFitBoxZSolver.Z_SOLVER_PSEUDOINV
    params.PQ_inv_thre = 1e-12
    return params


@contextmanager
def _thc_basis_context():
    mol = System.from_str(MOLECULE)
    opts = IntOptions(pq_thre=PQ_THRE)
    with (
        use_integral(mol, ("cc-pvdz", "cc-pvdz-ri"), opts=opts) as intw,
        use(thcfitbox, gridbox),
    ):
        yield mol, intw.bi


def _build_thc_grid_from_dft(mol, bi):
    """Build DFT grid and params from (mol, bi). Returns grid."""
    return build_dft_grid(
        mol=mol,
        shells_by_angmom=bi.shells_by_angmom,
        grid_type=DFT_GRID_TYPE,
        w_thre=W_THRE,
        preserve_order=True,
    )


def _build_thc_grid_from_thc_rdvr_file(mol):
    """Build THC grid from rdvr file and params from (mol). Returns grid."""
    return build_thc_grid(
        mol=mol,
        grid_type=THC_GRID_TYPE,
        grid_name=THC_GRID_NAME,
        w_thre=W_THRE,
    )


def _init_grid(prep_key: str, mol: System, bi: BasisInfo, params: THCFitBoxParams):
    """Enter basis context, build grid+params for prep_key, yield dict (grid, params)."""
    match prep_key:
        case "dft":
            g = _build_thc_grid_from_dft(mol, bi)
        case "dft_pruned":
            g = _build_thc_grid_from_dft(mol, bi)
            # Both THC (rdvr) grids and DFT grids can be pruned
            # Only DFT grids are used for testing because THC grids are much sparser
            params.GridPruneMode = THCFitBoxGridPruneMode.DIAG_THEN_CHOLESKY
            params.GridPruneDiagEps = 1e-3
            params.GridPruneCholeskyEps = 1e-4
        case "thc_rdvr":
            g = _build_thc_grid_from_thc_rdvr_file(mol)
        case _:
            raise ValueError(f"Unknown prep_key: {prep_key}")
    assert g.becke_weights is not None
    n_points_pruned = thcfitbox.init_and_prune(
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
    return n_points_pruned, bi.nao_cart


@pytest.mark.parametrize(
    "prep_key, ref_npoints, ref_nao, ref_x_fro",
    THC_X_CASES.values(),
    ids=THC_X_CASES.keys(),
)
def test_thc_x_properties(prep_key, ref_npoints, ref_nao, ref_x_fro):
    """X is (npoints, nao) with correct shape, finite entries, positive Frobenius norm, and matches reference values (x_fro)."""
    params = _reference_params()
    with _thc_basis_context() as (mol, bi):
        npoints, nao = _init_grid(prep_key, mol, bi, params)
        x = np.zeros((npoints, nao), dtype=np.float64)
        thcfitbox.build_x(x)
    assert x.shape == (ref_npoints, ref_nao)
    assert np.isclose(np.linalg.norm(x, "fro"), ref_x_fro, rtol=1e-8)


@pytest.mark.parametrize(
    "prep_key, z_method, ref_npoints, ref_z_fro, ref_z_trace",
    THC_Z_CASES.values(),
    ids=THC_Z_CASES.keys(),
)
def test_thc_z_properties(prep_key, z_method, ref_npoints, ref_z_fro, ref_z_trace):
    """Z is (npoints, npoints) symmetric, positive semi-definite, finite, and matches reference values (z_fro, z_trace)."""
    params = _reference_params()
    params.method = z_method
    if prep_key == "dft_pruned":
        params.GridPruneIncludeAux = (
            1 if z_method == THCFitBoxMethod.PLAIN_LSAO_2C else 0
        )
    with _thc_basis_context() as (mol, bi):
        npoints, _ = _init_grid(prep_key, mol, bi, params)
        z = np.zeros((npoints, npoints), dtype=np.float64)
        thcfitbox.build_z(params, 0.0, 0.0, z)
    z_rtol = 1e-5 if z_method == THCFitBoxMethod.PLAIN_LSAO_3C else 1e-8
    assert z.shape == (ref_npoints, ref_npoints)
    assert np.allclose(z, z.T), "Z should be symmetric"
    assert np.all(np.linalg.eigvalsh(z) >= -1e-8), "Z should be positive semi-definite"
    assert np.isclose(np.linalg.norm(z, "fro"), ref_z_fro, rtol=z_rtol)
    assert np.isclose(np.trace(z), ref_z_trace, rtol=z_rtol)
