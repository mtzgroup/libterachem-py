from tc.casscf import ActiveSpace, CASSCF
from tc.casscf.ci import DirectCI, pack_active_space_info
from tc.casscf.converger.ah_orbital_impl import AHOrbitalWorkspace
from tc.casscf.converger.ah_sigma_impl import (
    build_analytic_orbital_sigma_matvec,
    build_fd_fixed_rdm_orbital_sigma_matvec,
)
from tc.casscf.converger.ah_hessian_components_impl import JKCache, KtupqCache
from tc.casscf.converger.augmented_hessian import AugmentedHessian
from tc.casscf.converger.orbital_step_impl import OrbitalStepLayout
from tc.casscf.integrals import build_casscf_integrals
from terachem_util.integral import use_integral
from terachem_util.linalg import diagonalize_fock
from terachem_util.system import System

import numpy as np


def test_analytic_orbital_sigma_agrees_with_fd_fixed_rdm_on_tiny_system() -> None:
    h4 = System.from_str(
        "H 0.0 0.0 0.0\nH 0.0 0.0 0.8\nH 0.0 0.0 1.6\nH 0.0 0.0 2.4\n"
    ).with_(spinmult=1)
    active_space = ActiveSpace(num_active_orbitals=2, num_closed_orbitals=1)
    casscf = CASSCF(
        active_space=active_space,
        method=DirectCI(root_spaces={1: 1}),
        converger=AugmentedHessian(orbonly=True),
        max_macro_iter=1,
    )

    with use_integral(h4, "sto-3g") as intw:
        hcore = intw.build_hcore()
        e_nuc = intw.nn_repulsion()
        s, x = intw.compute_overlap()
        mo_energy, mo_coeff = diagonalize_fock(hcore, x)
        runtime, mo = casscf.prepare_initial_orbitals(mo_coeff, mo_energy, s)
        active_space_info = pack_active_space_info(mo, h4)
        integrals = build_casscf_integrals(intw, mo, runtime.mo_coeff, hcore, e_nuc)
        ci_result = casscf.method.solve(active_space_info, integrals, runtime.mo_energy)
        ws = AHOrbitalWorkspace()
        layout = OrbitalStepLayout.from_mo(mo)

        sigma_fd = build_fd_fixed_rdm_orbital_sigma_matvec(
            intw,
            runtime.mo_coeff,
            ci_result,
            mo,
            ws.invariants,
            1.0e-4,
        )
        sigma_analytic, _ = build_analytic_orbital_sigma_matvec(
            intw,
            runtime.mo_coeff,
            integrals,
            ci_result,
            mo,
            KtupqCache(20),
            (JKCache(20), JKCache(20)),
        )

        rng = np.random.default_rng(17)
        for _ in range(3):
            u = rng.normal(size=(layout.size,))
            v = rng.normal(size=(layout.size,))
            hu_fd = sigma_fd(u)
            hv_fd = sigma_fd(v)
            hu_an = sigma_analytic(u)
            hv_an = sigma_analytic(v)

            # The analytic backend is symmetric; compare against the symmetrized
            # bilinear form of the fd oracle.
            lhs = float(np.dot(u, hv_an))
            rhs = 0.5 * (float(np.dot(u, hv_fd)) + float(np.dot(v, hu_fd)))
            assert np.isclose(lhs, rhs, atol=2.0e-5, rtol=2.0e-4)

            assert np.isclose(
                float(np.dot(u, hv_an)),
                float(np.dot(v, hu_an)),
                atol=1.0e-10,
            )
