from tc.casscf.ci import pack_active_space_info
from tc.casscf.ci.direct import DirectCI
from tc.casscf.converger.orbital_grad_impl import build_orbital_gradient
from tc.casscf.converger.orbital_step_impl import apply_orbital_step
from tc.casscf.integrals import build_casscf_integrals
from tc.casscf.protocol import MOPartition
from terachem_util.integral import IntOptions, use_integral
from terachem_util.linalg import diagonalize_fock
from terachem_util.system import System

import numpy as np


def test_orbital_gradient_and_step_shapes(h2: System) -> None:
    with use_integral(h2, "sto-3g", opts=IntOptions().double()) as intw:
        hcore = intw.build_hcore()
        e_nuc = intw.nn_repulsion()
        overlap, x = intw.compute_overlap()
        mo_energy, mo_coeff = diagonalize_fock(hcore, x)
        mo = MOPartition(n_closed=0, n_active=2, nmo=mo_coeff.shape[1])
        active_space_info = pack_active_space_info(mo, h2)

        integrals = build_casscf_integrals(intw, mo, mo_coeff, hcore, e_nuc)
        ci = DirectCI(root_spaces={1: 1}).solve(active_space_info, integrals, mo_energy)
        grad = build_orbital_gradient(intw, integrals, mo, mo_coeff, ci.opdm, ci.tpdm)
        mo_next, _ = apply_orbital_step(
            mo_coeff, grad.g, grad.b, mo, hessian_floor=1.0e-8
        )

    assert grad.g_pq.shape == (2, 2)
    assert grad.b.ta.shape == (2, 0)
    assert np.isfinite(grad.max_orbital_gradient)
    assert np.allclose(mo_next.T @ overlap @ mo_next, np.eye(2), atol=1e-10)
