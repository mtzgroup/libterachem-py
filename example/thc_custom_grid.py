"""Custom-grid THC example: same basis/backend setup as tests/test_thc.py, grid from file."""

from pathlib import Path

import numpy as np

from terachem import gridbox, intbox, thcfitbox
from terachem.types.thcfitbox import THCFitBoxMethod, THCFitBoxParams
from terachem_util import gpubox, use
from terachem_util.basis import populate_auxbasis_shells, populate_basis_shells
from terachem_util.data import atomic_radius
from terachem_util.system import System
from terachem_util.units import Bohr

PQ_THRE = 1.0e-13
GPU_IDS = [0]
GRID_FILE = Path("custom_grid.txt")

MOLECULE = """
    O       99.814000000   100.835000000   101.232000000
    H       99.329200000    99.976800000   101.063000000
    H       99.151600000   101.561000000   101.414000000
"""

# Reference answers (match test_thc.py thc_rdvr case)
REF_NPOINTS = 219
REF_X_FRO = 7.937294098186498
REF_Z3C_FRO = 1872437.5727992319
REF_Z3C_TRACE = 2957611.3499350008


def _read_custom_grid(path: Path):
    with path.open("r") as fh:
        npoints = int(fh.readline().strip())
        data = np.loadtxt(fh)
    if data.shape[0] != npoints:
        raise ValueError(f"Expected {npoints} points, found {data.shape[0]}")
    centers = np.ascontiguousarray(data[:, 0].astype(np.int32))
    xyz = np.ascontiguousarray(data[:, 1:4], dtype=np.float64)
    w = np.ascontiguousarray(data[:, 4], dtype=np.float64)
    weights = np.ascontiguousarray(data[:, 5], dtype=np.float64)
    return npoints, centers, xyz, w, weights


def main() -> None:
    if not GRID_FILE.exists():
        raise FileNotFoundError(f"Grid file not found: {GRID_FILE}")

    print(f"Using GPU IDs: {GPU_IDS}", flush=True)
    print(f"Reading custom grid from: {GRID_FILE}", flush=True)
    mol = System.from_str(MOLECULE)
    natoms = len(mol.atm_names)
    atom_xyz = np.asarray(mol.geometry, dtype=np.float64)
    atom_radius = np.asarray(atomic_radius[mol.atm_names], dtype=np.float64) / Bohr

    with use(gpubox(GPU_IDS), intbox, thcfitbox, gridbox):
        print("Initialized boxes; building basis and loading grid...", flush=True)
        populate_auxbasis_shells(intbox, "cc-pvdz-ri", mol.atm_names)
        bi = populate_basis_shells(intbox, "cc-pvdz", mol.atm_names)
        intbox.update_coors(PQ_THRE, mol.geometry)

        npoints, centers, xyz, w, weights = _read_custom_grid(GRID_FILE)

        params = THCFitBoxParams()
        params.set_defaults()

        print("Calling thcfitbox.init_and_prune...", flush=True)
        npt = thcfitbox.init_and_prune(
            npoints, xyz, weights, centers, w, natoms, atom_xyz, atom_radius, params
        )
        nao = bi.nao_cart

        print("Building X / Z(3c)...", flush=True)
        x = np.zeros((npt, nao), dtype=np.float64)
        thcfitbox.build_x(x)

        params.method = THCFitBoxMethod.PLAIN_LSAO_3C
        z_3c = np.zeros((npt, npt), dtype=np.float64)
        thcfitbox.build_z(params, 0.0, 0.0, z_3c)

    x_fro = float(np.linalg.norm(x, "fro"))
    z3c_fro = float(np.linalg.norm(z_3c, "fro"))
    z3c_trace = float(np.trace(z_3c))

    assert npt == REF_NPOINTS
    assert np.isclose(x_fro, REF_X_FRO, rtol=1e-8)
    assert np.isclose(z3c_fro, REF_Z3C_FRO, rtol=1e-5)
    assert np.isclose(z3c_trace, REF_Z3C_TRACE, rtol=1e-5)


if __name__ == "__main__":
    main()
