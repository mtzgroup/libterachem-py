from terachem_box import gridbox, thcfitbox
from terachem_box.types.thcfitbox import THCFitBoxMethod, THCFitBoxParams
from terachem_util.integral import IntOptions, use_integral
from terachem_util.data import atomic_radius
from terachem_util.system import System
from terachem_util.context import use, gpubox
from terachem_util.units import Bohr

import numpy as np

import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 O  99.814000000  100.835000000  101.232000000
 H  99.329200000   99.976800000  101.063000000
 H  99.151600000  101.561000000  101.414000000
""")
basis = ("cc-pvdz", "cc-pvdz-ri")
opts = IntOptions(pq_thre=1e-13)

# Columns: atom index, x y z (Bohr), Becke-partitioned weight, fixed weight
grid = np.loadtxt(Path(__file__).parent / "custom_grid.txt", skiprows=1)
centers = np.ascontiguousarray(grid[:, 0], dtype=np.int32)
xyz, w, w_fixed = (np.ascontiguousarray(grid[:, i]) for i in (slice(1, 4), 4, 5))
radius = np.asarray(atomic_radius[mol.atm_names])
radius /= Bohr

with (
    use(gpubox([0])),
    use_integral(mol, basis, opts) as intw,
    use(thcfitbox, gridbox),
):
    params = THCFitBoxParams()
    params.set_defaults()
    natoms = len(mol.atm_names)
    npt = thcfitbox.init_and_prune(
        len(grid), xyz, w_fixed, centers, w, natoms, mol.geometry, radius, params
    )

    x = np.zeros((npt, intw.bi.nao_cart))
    thcfitbox.build_x(x)
    params.method = THCFitBoxMethod.PLAIN_LSAO_3C
    z = np.zeros((npt, npt))
    thcfitbox.build_z(params, 0.0, 0.0, z)

x_norm, z_norm, z_trace = np.linalg.norm(x), np.linalg.norm(z), np.trace(z)
print(f"Points after pruning: {npt}")
print(f"|X|={x_norm:.10f}  |Z|={z_norm:.6f}  tr Z={z_trace:.6f}")
assert npt == 219
assert np.isclose(x_norm, 7.937294098186498, rtol=1e-8)
assert np.isclose(z_norm, 1872437.5727992319, rtol=1e-5)
assert np.isclose(z_trace, 2957611.3499350008, rtol=1e-5)
