from tc.scf.scf import SCF
from tc.scf.hf import rhf, uhf
from tc.scf.dft import uks, functional
from tc.scf.converger import DIIS
from terachem_util.system import System
from terachem_util.integral import IntOptions, use_df_integral

from attrs import evolve

import numpy as np
import pytest


WATER = System.from_str("O 0 0 0\nH 0 -1.4 1.1\nH 0 1.4 1.1", unit="Bohr")
O2 = System.from_str("O 0 0 0\nO 0 0 2.26767", unit="Bohr").with_(spinmult=3)
H2 = System.from_str("H 0 0 0\nH 0 0 1.4", unit="Bohr")
DF = use_df_integral("cc-pvdz-rifit")

# fmt: off
# References: PySCF 2.14 (cart=True, cc-pvdz/cc-pvdz-ri, conv_tol=1e-12, Bohr),
# except O2 from TeraChem tests/DensityFitting/o2_cc_pvdz_uhf (PySCF 2.7).
REFERNCE_CASES = dict(
    water_jk=(
        WATER, rhf, DF,
        -76.02831026609242,
        [[0, 0, 0.004083612377],
         [0, 0.005336332891, -0.002041806188],
         [0, -0.005336332891, -0.002041806188]],
    ),
    water_rij=(
        WATER, rhf, use_df_integral("cc-pvdz-rifit", "j"),
        -76.02955406130455,
        [[0, 0, 0.004138818220],
         [0, 0.005363053518, -0.002069409110],
         [0, -0.005363053518, -0.002069409110]],
    ),
    o2_jk=(
        O2, uhf, DF,
        -149.632385027659,
        [[0, 0, -0.0800986423], [0, 0, 0.0800986423]],
    ),
)
# fmt: on


@pytest.mark.parametrize(
    "mol,method,factory,energy,gradient",
    REFERNCE_CASES.values(),
    ids=REFERNCE_CASES.keys(),
)
def test_df_reference(mol, method, factory, energy, gradient):
    scf = SCF(
        mol,
        "cc-pvdz",
        method(),
        integral_factory=factory,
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
        "cc-pvdz",
        uks(functional("camb3lyp")),
        integral_factory=DF,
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
    #              term, scale, distinct, symmetric, (fr, lr, omega)
    k_fr_sym=      ("k", -0.5, False,  True, (1.0, 0.0, 0.0)),
    k_lr_distinct= ("k", -0.5, True,   True, (0.0, 1.0, 0.3)),
    k_mixed_nonsym=("k", -0.5, False, False, (0.2, 0.7, 0.3)),
    j_fr_ident=    ("j",  1.0, False,  True, (1.0, 0.0, 0.0)),
    j_lr_distinct= ("j",  1.0, True,   True, (0.0, 1.0, 0.3)),
    j_mixed_ident= ("j", -1.0, False,  True, (0.2, 0.7, 0.3)),
)
# fmt: on


@pytest.mark.parametrize(
    "term,scale,distinct,symmetric,range_parameters",
    FD_GRAD_CASES.values(),
    ids=FD_GRAD_CASES.keys(),
)
def test_df_gradient_finite_difference(
    term, scale, distinct, symmetric, range_parameters
):
    opts = IntOptions(thre_all=1e-14).double()
    rng = np.random.default_rng(42)
    with DF(H2, "cc-pvdz", opts=opts) as w:
        p = rng.normal(size=(w.bi.nao_cart, w.bi.nao_cart)) * 0.1
        q = rng.normal(size=p.shape) * 0.1 if distinct else p
        if symmetric:
            p = np.ascontiguousarray(p + p.T)
            q = np.ascontiguousarray(q + q.T) if distinct else p
        fr, lr, omega = range_parameters
        fr, lr = fr * scale, lr * scale
        g = np.zeros_like(H2.geometry)
        if term == "j":
            w.j_grad(p, q, g, fr, lr, omega)
        else:
            w.k_grad(p, q, g, symmetric, fr, lr, omega)
    energies = []
    h = 1e-4
    for dz in (-h, h):
        xyz = H2.geometry.copy()
        xyz[1, 2] += dz
        with DF(evolve(H2, geometry=xyz), "cc-pvdz", opts=opts) as w:
            f = np.zeros_like(p)
            if term == "j":
                w.j_fock(q, f, fr, lr, omega)
            else:
                w.k_fock(q, f, fr, lr, omega, symmetric_density=symmetric)
            energies.append(0.5 * np.sum(p * f))
    np.testing.assert_allclose(
        g[1, 2], (energies[1] - energies[0]) / (2 * h), atol=2e-7, rtol=0
    )


def test_df_omega_guard():
    with DF(H2, "cc-pvdz", opts=IntOptions(omega=0.3).double()) as w:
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
    with DF(H2, "cc-pvdz") as w:
        p = np.eye(w.bi.nao_cart)
        with pytest.raises(AssertionError, match="identical nonsymmetric"):
            w.k_grad(p, p.copy(), np.zeros_like(H2.geometry), False)
