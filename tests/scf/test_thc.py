from tc.scf.scf import SCF
from tc.scf.hf import rhf
from tc.scf.dft import rks, functional
from tc.scf.converger import DIIS
from terachem_util.integral import (
    IntOptions,
    use_integral,
    use_df_for,
    use_thc_for,
    stack_layers,
)
from terachem_util.integral.thcfitbox import THCIntegralWrapper
from terachem_util.thc import fit_thc, thcfit_default_params, dft_grid, rdvr_grid
from terachem_util.system import System
from terachem_util.linalg import asarray
from terachem_box.types.thcfitbox import THCFitBoxGridPruneMode

import numpy as np
import pytest


WATER = System.from_str("O 0 0 0\nH 0 -1.4 1.1\nH 0 1.4 1.1", unit="Bohr")
OPTS = IntOptions(thre_all=1e-14).double()
BASIS = ("cc-pvdz", "cc-pvdz-ri")


@pytest.fixture(scope="module")
def water_density():
    scf = SCF(WATER, "cc-pvdz", rhf(), intopts=OPTS, converger=DIIS(conv_thre=1e-10))
    return scf.run().den


@pytest.fixture(scope="module")
def water_fit():
    # The pseudoinverse on the unpruned grid keeps |Z| ~ 1, so rounding stays below the tight checks below
    params = thcfit_default_params()
    params.GridPruneMode = THCFitBoxGridPruneMode.NONE
    with use_integral(WATER, BASIS, opts=OPTS) as iw:
        x, z = fit_thc(
            iw.system,
            iw.bi,
            dft_grid(0),
            params,
            pq_thre=iw.opts.pq_thre,
        )
    return x, z, THCIntegralWrapper(asarray(x), asarray(z))


def _einsum_jk(x, z, den):
    rho = np.einsum("Qr,Qs,rs->Q", x, x, den, optimize=True)
    j = np.einsum("Pm,P,Pn->mn", x, z @ rho, x, optimize=True)
    b = np.einsum("Pr,rs,Qs->PQ", x, den, x, optimize=True)
    k = np.einsum("Pm,PQ,Qn->mn", x, z * b, x, optimize=True)
    return j, k


def _df_jk(mol, den):
    nao = den.shape[0]
    j, k = np.zeros((nao, nao)), np.zeros((nao, nao))
    with use_integral(mol, BASIS, opts=OPTS) as iw, use_df_for()(iw) as iw:
        iw.j_fock(den, j, 1.0)
        iw.k_fock(den, k, 1.0)
    return j, k


def test_thc_contraction(water_fit, water_density):
    """Validate THC J/K against the THC formula in explicit einsum"""
    x, z, w = water_fit
    nao = x.shape[1]
    den = water_density

    jt, kt = np.zeros((nao, nao)), np.zeros((nao, nao))
    w.j_fock(den, jt, 1.0)
    w.k_fock(den, kt, 1.0)
    je, ke = _einsum_jk(x, z, den)
    np.testing.assert_allclose(jt, je, atol=1e-8, rtol=0)
    np.testing.assert_allclose(kt, ke, atol=1e-8, rtol=0)

    asym = np.random.default_rng(1).normal(size=(nao, nao))
    kt = np.zeros((nao, nao))
    w.k_fock(asym, kt, 1.0, symmetric_density=False)
    np.testing.assert_allclose(kt, _einsum_jk(x, z, asym)[1], atol=1e-8, rtol=0)


@pytest.mark.parametrize("symmetric", [True, False])
def test_thc_k_fock_mo_matches_k_fock(water_fit, symmetric):
    _, _, w = water_fit
    nao = w.x.shape[1]
    rng = np.random.default_rng(7)
    g = rng.normal(size=(nao, 10))[:, ::2] * 0.3
    h = g if symmetric else rng.normal(size=g.shape) * 0.3
    f0 = rng.normal(size=(nao, nao))
    f_mo, f_den, f_ref = f0.copy(), f0.copy(), f0.copy()
    w.k_fock_mo(g, h, f_mo, 0.7)
    w.k_fock(g @ h.T, f_den, 0.7, symmetric_density=symmetric)
    np.testing.assert_allclose(f_mo, f_den, atol=1e-10, rtol=0)
    w.k_fock_mo(g[:, :0], h[:, :0], f0, 0.7)
    np.testing.assert_array_equal(f0, f_ref)


def test_thc_jk_vs_df(water_fit, water_density):
    """Validate THC J/K against the density-fitted J/K it is fitted against"""
    den = water_density
    nao = den.shape[0]
    _, _, w = water_fit
    jt, kt = np.zeros((nao, nao)), np.zeros((nao, nao))
    w.j_fock(den, jt, 1.0)
    w.k_fock(den, kt, 1.0)

    jd, kd = _df_jk(WATER, den)
    assert np.max(np.abs(jt - jd)) < 1e-5
    assert np.max(np.abs(kt - kd)) < 1e-5


# References average the energy over rigid translations (grid pruning may fluctuate)
# fmt: off
SCF_CASES = dict(
    #             mol,   method,                           grid,                       terms, energy
    rhf_dft_jk  =(WATER, rhf,                              dft_grid(0),                "jk",  -76.0283102920),
    rhf_dft_j   =(WATER, rhf,                              dft_grid(0),                "j",   -76.0295540832),
    rhf_rdvr_jk =(WATER, rhf,                              rdvr_grid("cc-pvdz-rdvr3"), "jk",  -75.9927703235),
    # Pruning scatters plain-THC O2 by ~1e-5, so pruned UHF is covered by test_anchored.py instead
    # uhf_dft_jk  =(O2,    uhf,                              dft_grid(0),                "jk", -149.6323813417),
    rks_b3lyp_jk=(WATER, lambda: rks(functional("b3lyp")), dft_grid(0),                "jk",  -76.4224254921),
)
# fmt: on


@pytest.mark.parametrize(
    "mol,method,grid,terms,energy", SCF_CASES.values(), ids=SCF_CASES.keys()
)
def test_thc_scf(mol, method, grid, terms, energy):
    r = SCF(
        mol,
        BASIS,
        method(),
        integral_layers=[use_thc_for(grid, terms)],
        intopts=OPTS,
        converger=DIIS(conv_thre=1e-9),
    ).run()
    assert r.converged
    np.testing.assert_allclose(r.energy, energy, rtol=0, atol=5e-6)


def test_thc_preserves_xc_grid(water_density):
    """Regression test for GridBox reuse when THC and DFT coexist"""
    xc = functional("b3lyp")
    den = 0.5 * water_density
    nao = den.shape[0]

    def xc_energy(*layers):
        with (
            use_integral(WATER, BASIS, opts=OPTS) as iw,
            stack_layers(iw, *layers) as iw,
            xc(iw, polarized=False) as iw,
        ):
            exc, _ = iw.xc_fock(den, np.zeros((nao, nao)))
            return exc

    exc_plain = xc_energy()
    exc_thc = xc_energy(use_thc_for(dft_grid(0)))
    assert abs(exc_thc - exc_plain) < 1e-10


def test_thc_rejects_range_separation(water_fit):
    _, _, w = water_fit
    nao = w.x.shape[1]
    den, fock = np.eye(nao), np.zeros((nao, nao))
    with pytest.raises(NotImplementedError):
        w.k_fock(den, fock, 0.0, 0.2, 0.3)
    with pytest.raises(NotImplementedError):
        w.k_fock_mo(den[:, :2], den[:, :2], fock, 0.0, 0.2, 0.3)
    with pytest.raises(NotImplementedError):
        w.j_fock(den, fock, 0.0, 0.2)
