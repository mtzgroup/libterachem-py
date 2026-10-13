from tc.scf.dft import rks
from tc.scf import SCF
from terachem_util.integral import use_xc_grid, KParams
from terachem_util.system import System

from attrs import evolve
import numpy as np

from contextlib import contextmanager
import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 H -2.48126  1.95909  2.293070
 H -2.60783  2.63895  0.902916
 O -2.15230  1.93581  1.384490
""")


# This implements terachem_util.integral.XCFunctional
# A terachem_util.integral.XCFunctional is like a specialized terachem_util.integral.IntegralLayer
@contextmanager
def slaterx(intw, *, polarized):
    assert not polarized
    with use_xc_grid(intw) as intw_g:
        grid = intw_g.grid
        assert grid is not None

        def xc_fock(density, fock):
            # rho(r) = sum_pq D^a_pq phi_p(r) phi_q(r)
            rho = np.zeros(grid.num_grids)
            grid.collocate_o0(density, rho)
            rho *= 2.0
            v = -np.cbrt(3.0 / np.pi * rho)
            grid.vxc_fock_o0(v, fock)  # fock_pq += sum_P w_P v_P phi_p phi_q
            return grid.integrate(0.75 * v * rho), grid.integrate(rho)

        # Kparams=0.0: no exact exchange
        yield evolve(intw_g, xc_fock=xc_fock, k_params=KParams(0.0))


scf = SCF(mol, basis="def2-svp", method=rks(slaterx))

with scf.session() as s:
    energy = s.energy()
    print(f"Slater exchange energy: {energy:.10f}")

    # Reuse the grid for real-space analysis of the converged density
    grid, den = s.intw.grid, s.result.den
    assert grid is not None
    npoint = grid.num_grids
    xyz, w = np.empty((npoint, 3)), np.empty(npoint)
    grid.get_grid(xyz, w)  # points in Bohr, total (Becke-partitioned) weights
    rho = np.zeros(npoint)
    grid.collocate_o0(den, rho)
    dipole = mol.charges @ mol.geometry - (w * rho) @ xyz
    print(f"Dipole moment μ (a.u.): {dipole}  |μ| = {np.linalg.norm(dipole):.6f}")

# reference value from TeraChem built-in slaterx functional
assert np.isclose(energy, -75.1353391634, rtol=0, atol=1e-8)
# reference values from PySCF lda_x (cart=True)
assert np.allclose(dipole, [-0.523140, 0.484443, 0.284681], rtol=0, atol=2e-4)
