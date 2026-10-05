from tc.casscf import ActiveSpace, CASSCF
from tc.casscf.ci.direct import DirectCI
from tc.casscf.gradient import StateSpecificTarget
from tc.scf import SCF
from tc.scf.hf import rhf
from terachem_util.integral import (
    IntOptions,
    k_fock_mo_density,
    k_grad_mo_density,
    stack_layers,
    use_df_for,
)

from ..scf.test_df import BASIS, DF, WATER, spy_mo, without_mo_k

import numpy as np
import pytest

INTOPTS = IntOptions(thre_all=1e-14).double()


@pytest.mark.parametrize("psd", [True, False], ids=["psd", "indefinite"])
def test_k_mo_density_matches_k(psd):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(6, 3))
    d = (x * [1.0, 0.5, 0.2 if psd else -0.2]) @ x.T
    calls = []
    spies = spy_mo("k_fock_mo", calls), spy_mo("k_grad_mo", calls)
    with DF(WATER, BASIS, opts=INTOPTS) as w:
        c = rng.normal(size=(w.bi.nao_cart, 6)) * 0.3
        out = []
        for layers in (spies, [without_mo_k]):
            f, g = np.zeros((len(c), len(c))), np.zeros_like(WATER.geometry)
            with stack_layers(w, *layers) as iw:
                k_fock_mo_density(iw, d, c, f, 0.7)
                k_grad_mo_density(iw, d, c, g, 0.7)
            out.append((f, g))
    # PSD densities reach the backend as one shared rank-sized factor.
    assert calls == [(psd, 3)] * 2
    for mo_k, den_k in zip(*out, strict=True):
        np.testing.assert_allclose(mo_k, den_k, atol=1e-10, rtol=0)


def test_df_casscf_k_mo_matches_k():
    calls = []
    spies = [spy_mo("k_fock_mo", calls), spy_mo("k_grad_mo", calls)]
    scf = SCF(WATER, BASIS, rhf(), integral_layers=[use_df_for()], intopts=INTOPTS)
    results = []
    with scf.session() as s:
        for layers in (spies, [without_mo_k]):
            casscf = CASSCF(
                active_space=ActiveSpace(num_active_orbitals=4, num_closed_orbitals=3),
                method=DirectCI(root_spaces={1: 2}),
                integral_layers=[*layers],
            )
            with casscf.session(s) as sc:
                assert sc.result.converged
                # the state-specific Z-vector solve exercises the orbital Hessian K terms
                results.append((sc.energy(), sc.gradient(StateSpecificTarget(1))))
    assert calls
    (e_mo, g_mo), (e_den, g_den) = results
    np.testing.assert_allclose(e_mo, e_den, atol=1e-9, rtol=0)
    np.testing.assert_allclose(g_mo, g_den, atol=1e-7, rtol=0)
