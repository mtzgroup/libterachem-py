from tc.scf.scf import SCF
from tc.scf.hf import rhf, uhf
from tc.scf.converger import DIIS
from tc.scf.protocol import SCFMethod
from terachem_util.system import System
from terachem_util.basis import MAX_ANGMOM_AO, BasisInfo, load_basis
from terachem_util.ecp import AtomECP
from terachem_util.integral import IntOptions

import pytest
import numpy as np

from collections.abc import Callable


def load_ecp(basis_name: str) -> dict[str, AtomECP]:
    basis = load_basis(basis_name, max_angmom=MAX_ANGMOM_AO)
    return {atm: ab.ecp for atm, ab in basis.items() if ab.ecp is not None}


def test_parse_ecp_local_and_projectors():
    na = load_ecp("lanl2dz_ecp")["Na"]
    assert (na.n_core, na.max_l) == (10, 2)
    local = [b for b in na.blocks if b.is_local]
    assert len(local) == 1
    assert local[0].angl == 2  # local channel sits at MAXL
    # projectors carry their physical angular momentum, label order notwithstanding
    proj = {b.angl: b for b in na.blocks if not b.is_local}
    assert set(proj) == {0, 1}
    # first D-UL term: power column 1 -> stored 1 - 2 = -1
    assert local[0].powers[0] == -1
    assert local[0].exps[0] == pytest.approx(175.5502590)
    assert local[0].coeffs[0] == pytest.approx(-10.0)


def test_parse_ecp_higher_l():
    ru = load_ecp("def2-msvp")["Ru"]
    assert (ru.n_core, ru.max_l) == (28, 3)
    assert [b.angl for b in ru.blocks if b.is_local] == [3]
    assert sorted(b.angl for b in ru.blocks if not b.is_local) == [0, 1, 2]
    assert "Si" not in load_ecp("def2-msvp")  # main-group atom: no ECP


def test_basisinfo_carries_ecp():
    mol = System.from_str("H 0 0 0\nCl 0 0 1.2746")
    bi = BasisInfo.from_basis_file("lanl2dz_ecp", mol.atm_names)
    assert bi.has_ecp
    assert bi.core_electrons.tolist() == [0, 10]
    assert bi.n_core_electrons == 10
    assert bi.ecp[0] is None and bi.ecp[1] is not None
    # true Z stays on the System; the basis reports the valence view
    assert list(mol.charges) == [1, 17]
    assert mol.n_electrons == 18
    assert bi.effective_charges(mol).tolist() == [1, 7]
    assert bi.valence_spin(mol) == (4, 4)  # 8 valence electrons, singlet


def test_basisinfo_without_ecp():
    mol = System.from_str("H 0 0 0\nH 0 0 0.74")
    bi = BasisInfo.from_basis_file("lanl2dz_ecp", mol.atm_names)
    assert not bi.has_ecp
    assert bi.effective_charges(mol).tolist() == [1, 1]
    assert bi.valence_spin(mol) == (1, 1)


# fmt: off
ECP_SCF_CASES = dict(
    rhf_hcl=(
        "H 0 0 0\nCl 0 0 1.2746",
        (0, 1),
        rhf,
        -15.2767521879,
        [[0.0, 0.0,  0.0089917878],
         [0.0, 0.0, -0.0089917878]],
    ),
    uhf_sh=(
        "S 0 0 0\nH 0 0 1.34",
        (0, 2),
        uhf,
        -10.4428330974,
        [[0.0, 0.0,  0.0120695722],
         [0.0, 0.0, -0.0120695722]],
    ),
)
# fmt: on


@pytest.mark.parametrize(
    "geom, charge_mult, method_factory, expected_energy, expected_gradient",
    ECP_SCF_CASES.values(),
    ids=ECP_SCF_CASES.keys(),
)
def test_ecp_scf(
    geom: str,
    charge_mult: tuple[int, int],
    method_factory: Callable[[], SCFMethod],
    expected_energy: float,
    expected_gradient,
):
    charge, mult = charge_mult
    mol = System.from_str(geom).with_(charge=charge, spinmult=mult)
    scf = SCF(
        mol,
        basis="lanl2dz_ecp",
        method=method_factory(),
        converger=DIIS(),
        intopts=IntOptions(thre_all=1e-14).double(),
        max_iter=20,
    )
    with scf.session() as s:
        assert s.result.converged
        assert np.isclose(s.energy(), expected_energy, atol=1e-7)
        assert np.allclose(s.gradient(), expected_gradient, atol=1e-6)
