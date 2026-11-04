from tc.guess import sad_guess, hcore_guess
from tc.scf.scf import SCF
from tc.scf.anchored import AnchoredJK
from tc.scf.hf import rhf, uhf
from tc.scf.dft import rks, functional
from tc.scf.converger import DIIS
from terachem_util.integral import IntOptions, use_thc_for, use_df_for
from terachem_util.thc import dft_grid, rdvr_grid
from terachem_util.system import System

import pytest

WATER = System.from_str("O 0 0 0\nH 0 -1.4 1.1\nH 0 1.4 1.1", unit="Bohr")
O2 = System.from_str("O 0 0 0\nO 0 0 2.26767", unit="Bohr").with_(spinmult=3)
OPTS = IntOptions(thre_all=1e-14)
BASIS = ("cc-pvdz", "cc-pvdz-ri")

# References average the energy over rigid translations (grid pruning may fluctuate)
# fmt: off
ANCHORED_CASES = dict(
    #             mol,   method,                            grid,                       energy,          atol
    # exact -76.0273238612, plain THC +3.5e-2
    rhf_rdvr    =(WATER, rhf,                               rdvr_grid("cc-pvdz-rdvr3"), -76.0272047492,  1e-7),
    # exact -76.4204550736, plain THC -2.0e-3
    rks_b3lyp   =(WATER, lambda: rks(functional("b3lyp")),  dft_grid(0),                -76.4204904463,  1e-7),
    # exact -149.6308664177, plain THC -1.5e-3
    uhf         =(O2,    uhf,                               dft_grid(0),                -149.6307338254, 1e-6),
)
# fmt: on


@pytest.mark.parametrize(
    "mol,method,grid,energy,atol", ANCHORED_CASES.values(), ids=ANCHORED_CASES.keys()
)
def test_anchored_thc(mol, method, grid, energy, atol):
    layers = [use_thc_for(grid)]
    # The first cycle sees the exact Fock of the SAD density
    e_exact = run(mol, method(), sad_guess, [], 1).energy
    e_anchored = run(mol, method(), sad_guess, layers, 1, anchored=True).energy
    assert e_anchored == pytest.approx(e_exact, abs=1e-8)

    for incremental in (True, False):
        r = run(mol, method(), sad_guess, layers, 100, incremental, anchored=True)
        assert r.converged
        assert r.energy == pytest.approx(energy, abs=atol)


def test_anchored_hcore_guess():
    layers = [use_thc_for(dft_grid(0))]
    e_exact = run(WATER, rhf(), hcore_guess, [], 1).energy
    e_anchored = run(WATER, rhf(), hcore_guess, layers, 1, anchored=True).energy
    assert e_anchored == pytest.approx(e_exact, abs=1e-8)


def test_anchored_rejects():
    with pytest.raises(ValueError):
        run(WATER, rhf(), sad_guess, [], 1, anchored=True)
    scf = SCF(
        WATER,
        BASIS,
        rhf(),
        external_methods=[AnchoredJK()],
        integral_layers=[use_df_for()],
        intopts=OPTS,
    )
    with scf.session() as session, pytest.raises(NotImplementedError):
        session.gradient()


def run(mol, method, guess_fn, layers, max_iter, incremental=None, anchored=False):
    return SCF(
        mol,
        BASIS,
        method,
        external_methods=[AnchoredJK()] if anchored else [],
        guess_fn=guess_fn,
        integral_layers=layers,
        intopts=OPTS,
        converger=DIIS(conv_thre=1e-9),
        max_iter=max_iter,
        incremental=incremental,
    ).run()
