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
GRID_FILE = Path(__file__).resolve().parents[0] / "custom_grid.txt"

MOLECULE = """
    O       99.814000000   100.835000000   101.232000000
    H       99.329200000    99.976800000   101.063000000
    H       99.151600000   101.561000000   101.414000000
"""

# Reference answers (match test_thc.py thc_rdvr case)
REF_NPOINTS = 219
REF_X_FRO = 7.937294098186498
REF_Z2C_FRO = 2308775.2895528744
REF_Z2C_TRACE = 2327599.0547386548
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
    w = np.zeros(npoints, dtype=np.float64)  # Becke weights do not need to be passed in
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

        print("Building X / Z(2c) / Z(3c)...", flush=True)
        x = np.zeros((npt, nao), dtype=np.float64)
        thcfitbox.build_x(x)

        params.method = THCFitBoxMethod.PLAIN_LSAO_2C
        z_2c = np.zeros((npt, npt), dtype=np.float64)
        thcfitbox.build_z(params, 0.0, 0.0, z_2c)

        params.method = THCFitBoxMethod.PLAIN_LSAO_3C
        z_3c = np.zeros((npt, npt), dtype=np.float64)
        thcfitbox.build_z(params, 0.0, 0.0, z_3c)

    x_fro = float(np.linalg.norm(x, "fro"))
    z2c_fro = float(np.linalg.norm(z_2c, "fro"))
    z2c_trace = float(np.trace(z_2c))
    z3c_fro = float(np.linalg.norm(z_3c, "fro"))
    z3c_trace = float(np.trace(z_3c))

    # Match test tolerances used in tests/test_thc_old.py.
    rtol_default = 1e-8
    rtol_3c = 1e-5

    checks = [
        ("npoints", npt, REF_NPOINTS, npt == REF_NPOINTS),
        ("x_fro", x_fro, REF_X_FRO, np.isclose(x_fro, REF_X_FRO, rtol=rtol_default)),
        (
            "z2c_fro",
            z2c_fro,
            REF_Z2C_FRO,
            np.isclose(z2c_fro, REF_Z2C_FRO, rtol=rtol_default),
        ),
        (
            "z2c_trace",
            z2c_trace,
            REF_Z2C_TRACE,
            np.isclose(z2c_trace, REF_Z2C_TRACE, rtol=rtol_default),
        ),
        (
            "z3c_fro",
            z3c_fro,
            REF_Z3C_FRO,
            np.isclose(z3c_fro, REF_Z3C_FRO, rtol=rtol_3c),
        ),
        (
            "z3c_trace",
            z3c_trace,
            REF_Z3C_TRACE,
            np.isclose(z3c_trace, REF_Z3C_TRACE, rtol=rtol_3c),
        ),
    ]

    print(f"Loaded grid points: {npoints}")
    print(f"Post-prune points: {npt}")
    print(f"X shape: {x.shape}")
    print(f"Z(2c) shape: {z_2c.shape}")
    print(f"Z(3c) shape: {z_3c.shape}")
    print("")
    print("Reference comparison:")
    for name, actual, ref, ok in checks:
        status = "PASS" if ok else "FAIL"
        print(f"{status:4s} {name:10s} actual={actual:.15g} ref={ref:.15g}")


if __name__ == "__main__":
    main()
