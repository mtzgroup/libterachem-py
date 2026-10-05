from tc.scf.scf import SCF
from tc.scf.hf import rhf, uhf, rohf
from tc.scf.dft import rks, uks, functional
from tc.scf.converger import DIIS
from terachem_util.system import System
from terachem_util.integral import IntOptions, use_integral, use_df_for, chained

from attrs import evolve

import numpy as np
import pytest

from contextlib import contextmanager


WATER = System.from_str("O 0 0 0\nH 0 -1.4 1.1\nH 0 1.4 1.1", unit="Bohr")
O2 = System.from_str("O 0 0 0\nO 0 0 2.26767", unit="Bohr").with_(spinmult=3)
H2 = System.from_str("H 0 0 0\nH 0 0 1.4", unit="Bohr")
BASIS = ("cc-pvdz", "cc-pvdz-rifit")
DF = chained(use_integral, use_df_for())

# fmt: off
# References: PySCF 2.14 (cart=True, cc-pvdz/cc-pvdz-ri, conv_tol=1e-12, Bohr),
# except O2 from TeraChem tests/DensityFitting/o2_cc_pvdz_uhf (PySCF 2.7).
REFERENCE_CASES = dict(
    water_jk=(
        WATER, rhf, use_df_for(),
        -76.02831026609242,
        [[0, 0, 0.004083612377],
         [0, 0.005336332891, -0.002041806188],
         [0, -0.005336332891, -0.002041806188]],
    ),
    water_rij=(
        WATER, rhf, use_df_for("j"),
        -76.02955406130455,
        [[0, 0, 0.004138818220],
         [0, 0.005363053518, -0.002069409110],
         [0, -0.005363053518, -0.002069409110]],
    ),
    o2_jk=(
        O2, uhf, use_df_for(),
        -149.632385027659,
        [[0, 0, -0.0800986423], [0, 0, 0.0800986423]],
    ),
)
# fmt: on


@pytest.mark.parametrize(
    "mol,method,layer,energy,gradient",
    REFERENCE_CASES.values(),
    ids=REFERENCE_CASES.keys(),
)
def test_df_reference(mol, method, layer, energy, gradient):
    scf = SCF(
        mol,
        BASIS,
        method(),
        integral_layers=[layer],
        intopts=IntOptions(thre_all=1e-14).double(),
        converger=DIIS(conv_thre=1e-9),
    )
    with scf.session() as s:
        assert s.result.converged
        np.testing.assert_allclose(s.energy(), energy, atol=1e-7, rtol=0)
        np.testing.assert_allclose(s.gradient(), gradient, atol=1e-6, rtol=0)


def test_df_range_separated():
    mol = System.from_str("O 0 0 0\nH 0 0 1.8", unit="Bohr").with_(spinmult=2)
    scf = SCF(
        mol,
        BASIS,
        uks(functional("camb3lyp")),
        integral_layers=[use_df_for()],
        intopts=IntOptions(thre_all=1e-14, grid_type=4).double(),
        converger=DIIS(conv_thre=1e-7),
    )
    with scf.session() as s:
        assert s.result.converged
        # PySCF DF-UKS, grids.level=6
        np.testing.assert_allclose(s.energy(), -75.70799728631913, atol=2e-6, rtol=0)
        np.testing.assert_allclose(
            s.gradient(),
            [[0, 0, 0.029678901508], [0, 0, -0.029678728888]],
            atol=1e-5,
            rtol=0,
        )


# fmt: off
FD_GRAD_CASES = dict(
    #              term, distinct, symmetric, (fr, lr, omega)
    k_fr_sym=      ("k", False,  True, (1.0, 0.0, 0.0)),
    k_lr_distinct= ("k", True,   True, (0.0, 1.0, 0.3)),
    k_mixed_nonsym=("k", False, False, (0.2, 0.7, 0.3)),
    j_fr_ident=    ("j", False,  True, (1.0, 0.0, 0.0)),
    j_lr_distinct= ("j", True,   True, (0.0, 1.0, 0.3)),
    j_mixed_ident= ("j", False,  True, (0.2, 0.7, 0.3)),
)
# fmt: on


@pytest.mark.parametrize(
    "term,distinct,symmetric,range_parameters",
    FD_GRAD_CASES.values(),
    ids=FD_GRAD_CASES.keys(),
)
def test_df_gradient_finite_difference(term, distinct, symmetric, range_parameters):
    opts = IntOptions(thre_all=1e-14).double()
    rng = np.random.default_rng(42)

    def random_density(n):
        a = rng.normal(size=(n, n)) * 0.1
        return a + a.T if symmetric else a

    with DF(H2, BASIS, opts=opts) as w:
        p = random_density(w.bi.nao_cart)
        q = random_density(w.bi.nao_cart) if distinct else p
        g = np.zeros_like(H2.geometry)
        if term == "j":
            w.j_grad(p, q, g, *range_parameters)
        else:
            w.k_grad(p, q, g, symmetric, *range_parameters)
    energies = []
    h = 1e-4
    for dz in (-h, h):
        xyz = H2.geometry.copy()
        xyz[1, 2] += dz
        with DF(evolve(H2, geometry=xyz), BASIS, opts=opts) as w:
            f = np.zeros_like(p)
            if term == "j":
                w.j_fock(q, f, *range_parameters)
            else:
                w.k_fock(q, f, *range_parameters, symmetric_density=symmetric)
            energies.append(0.5 * np.sum(p * f))
    np.testing.assert_allclose(
        g[1, 2], (energies[1] - energies[0]) / (2 * h), atol=2e-7, rtol=0
    )


def test_df_omega_guard():
    with DF(H2, BASIS, opts=IntOptions(omega=0.3).double()) as w:
        p = np.eye(w.bi.nao_cart)
        f = np.zeros_like(p)
        w.k_fock(p, f, 0.0, 1.0)
        w.k_fock(p, f, 0.0, 1.0, 0.3)
        with pytest.raises(ValueError, match="omega"):
            w.k_fock(p, f, 0.0, 1.0, 0.4)
        # J and K own separate long-range tensor slots.
        w.j_fock(p, f, 0.0, 1.0, 0.4)
        with pytest.raises(ValueError, match="omega"):
            w.j_fock(p, f, 0.0, 1.0, 0.3)


def test_df_distinct_nonsymmetric_gradient_rejected():
    with DF(H2, BASIS) as w:
        p = np.eye(w.bi.nao_cart)
        with pytest.raises(AssertionError, match="identical nonsymmetric"):
            w.k_grad(p, p.copy(), np.zeros_like(H2.geometry), False)


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize(
    "range_parameters", [(0.7, 0.0, 0.0), (0.0, -0.4, 0.3), (0.2, 0.7, 0.3)]
)
def test_df_k_mo_matches_k(range_parameters, symmetric):
    with DF(WATER, BASIS, opts=IntOptions(thre_all=1e-14).double()) as w:
        assert w.k_fock_mo is not None and w.k_grad_mo is not None
        rng = np.random.default_rng(7)
        nao = w.bi.nao_cart
        g = rng.normal(size=(nao, 10))[:, ::2] * 0.3
        h = g if symmetric else rng.normal(size=g.shape) * 0.3
        d = g @ h.T
        f0 = rng.normal(size=(nao, nao))
        g0 = rng.normal(size=WATER.geometry.shape)
        f_mo, f_den, f_empty = f0.copy(), f0.copy(), f0.copy()
        g_mo, g_den, g_empty = g0.copy(), g0.copy(), g0.copy()
        w.k_fock_mo(g, h, f_mo, *range_parameters)
        w.k_fock(d, f_den, *range_parameters, symmetric_density=symmetric)
        w.k_grad_mo(g, h, g_mo, *range_parameters)
        w.k_grad(d, d, g_den, symmetric, *range_parameters)
        np.testing.assert_allclose(f_mo, f_den, atol=1e-10, rtol=0)
        np.testing.assert_allclose(g_mo, g_den, atol=1e-10, rtol=0)
        w.k_fock_mo(g[:, :0], h[:, :0], f_empty, *range_parameters)
        w.k_grad_mo(g[:, :0], h[:, :0], g_empty, *range_parameters)
        np.testing.assert_array_equal(f_empty, f0)
        np.testing.assert_array_equal(g_empty, g0)


# fmt: off
MO_K_CASES = dict(
    water_rhf=(WATER, rhf),
    o2_rohf=  (O2, rohf),
    water_rks=(WATER, lambda: rks(functional("wb97x"))),
    o2_uks=   (O2, lambda: uks(functional("wb97x"))),
)
# fmt: on


@pytest.mark.parametrize("mol,method", MO_K_CASES.values(), ids=MO_K_CASES.keys())
def test_df_scf_k_mo_matches_k(mol, method):
    fock_calls, grad_calls = [], []
    with_mo = [spy_mo("k_fock_mo", fock_calls), spy_mo("k_grad_mo", grad_calls)]
    without_mo = [without_mo_k]
    results = []
    for layers in (with_mo, without_mo):
        scf = SCF(
            mol,
            BASIS,
            method(),
            integral_layers=[use_df_for(), *layers],
            intopts=IntOptions(thre_all=1e-14).double(),
            converger=DIIS(conv_thre=1e-7),
            timing=True,
        )
        with scf.session() as s:
            assert s.result.converged
            results.append((s.energy(), s.gradient()))
    assert fock_calls and grad_calls
    (e_mo, g_mo), (e_den, g_den) = results
    np.testing.assert_allclose(e_mo, e_den, atol=1e-9, rtol=0)
    np.testing.assert_allclose(g_mo, g_den, atol=1e-7, rtol=0)


@contextmanager
def without_mo_k(intw):
    yield evolve(intw, k_fock_mo=None, k_grad_mo=None)


def spy_mo(name, calls):
    @contextmanager
    def spy(intw):
        inner = getattr(intw, name)

        def mo(left, right, *args):
            calls.append((left is right, left.shape[1]))
            inner(left, right, *args)

        yield intw if inner is None else evolve(intw, **{name: mo})

    return spy
