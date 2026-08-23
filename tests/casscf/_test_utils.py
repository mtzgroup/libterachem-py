from tc.casscf import ActiveSpace, CASSCF
from tc.casscf.ci import DirectCI
from tc.casscf.ci.protocol import CIResult, CISolver
from tc.casscf.ci.util import pack_active_space_info
from tc.casscf.integrals import CASSCFIntegrals, build_casscf_integrals
from tc.casscf.protocol import MOPartition
from tc.casscf.session import CASSCFSession
from tc.scf import SCF
from tc.scf.hf import rhf
from terachem_util.integral import IntWrapper, use_integral
from terachem_util.linalg import diagonalize_fock
from terachem_util.system import System
from terachem_util.typing import NDArrayf64

from attrs import frozen

from contextlib import contextmanager
from collections.abc import Iterator

H2 = System.from_str("H 0.0 0.0 0.0\nH 0.0 0.0 0.74").with_(spinmult=1)
H3 = System.from_str("H 0.0 0.0 0.0\nH 0.0 0.0 0.74\nH 0.0 0.0 1.48").with_(spinmult=2)
H4_CHAIN = System.from_str(
    "H 0.0 0.0 0.0\nH 0.0 0.0 0.8\nH 0.0 0.0 1.6\nH 0.0 0.0 2.4\n"
).with_(spinmult=1)
H4_ACTIVE_SPACE = ActiveSpace(num_active_orbitals=2, num_closed_orbitals=1)


@frozen
class CIWorkspace:
    intw: IntWrapper
    mo: MOPartition
    mo_energy: NDArrayf64
    mo_coeff: NDArrayf64
    integrals: CASSCFIntegrals
    solver: CISolver

    def solve(self) -> CIResult:
        return self.solver.solve(self.integrals, self.mo_energy)


@contextmanager
def build_ci_workspace(
    mol: System,
    solver: CISolver,
    n_closed: int,
    n_active: int,
    basis: str = "sto-3g",
) -> Iterator[CIWorkspace]:
    with use_integral(mol, basis) as intw:
        hcore = intw.build_hcore()
        e_nuc = intw.nn_repulsion()
        _, x = intw.compute_overlap()
        mo_energy, mo_coeff = diagonalize_fock(hcore, x)
        mo = MOPartition(n_closed=n_closed, n_active=n_active, nmo=mo_coeff.shape[1])
        integrals = build_casscf_integrals(intw, mo, mo_coeff, hcore, e_nuc)
        active_space_info = pack_active_space_info(mo, mol)

        with solver.use(active_space_info, mo):
            yield CIWorkspace(
                intw=intw,
                mo=mo,
                mo_energy=mo_energy,
                mo_coeff=mo_coeff,
                integrals=integrals,
                solver=solver,
            )


@contextmanager
def build_casscf_session(
    mol: System,
    solver: DirectCI,
    active_space: ActiveSpace,
    basis: str = "sto-3g",
    max_macro_iter: int = 1,
) -> Iterator[CASSCFSession]:
    scf = SCF(mol=mol, basis=basis, method=rhf())
    casscf = CASSCF(
        active_space=active_space, method=solver, max_macro_iter=max_macro_iter
    )

    with scf.session() as scf_session:
        with casscf.session(scf_session) as session:
            yield session
