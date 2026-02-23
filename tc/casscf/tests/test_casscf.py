from tc.casscf import ActiveSpace, CASSCF
from tc.casscf.converger import ConvergerResult
from tc.casscf.ci import CIResult
from tc.scf import SCF
from tc.scf.hf import rhf
from terachem_util.system import System

from attrs import define
import numpy as np


def test_method_and_converger_protocol(h2: System) -> None:
    @define
    class DummyMethod:
        called: bool = False

        def solve(self, active_space_info, integrals, mo_energy):
            self.called = True
            na = active_space_info.num_active_orbitals
            return CIResult(
                state_energies=np.array([-1.0], dtype=np.float64),
                ci_vectors=np.zeros((1, 1), dtype=np.float64),
                opdm=np.eye(na, dtype=np.float64),
                tpdm=np.zeros((na * na, na * na), dtype=np.float64),
                sa_energy=-1.0,
            )

    @define
    class DummyConverger:
        called: bool = False
        hook_called: bool = False

        def reset(self) -> None:
            self.called = False

        def _hook_casscf_prerun(self, tab) -> None:
            self.hook_called = True

        def step(self, ctx, runtime, *args, **kwargs):
            self.called = True
            return ConvergerResult(
                mo_coeff=runtime.mo_coeff,
                converged=True,
            )

    method = DummyMethod()
    converger = DummyConverger()
    scf = SCF(mol=h2, basis="sto-3g", method=rhf(h2))
    casscf = CASSCF(
        active_space=ActiveSpace(num_active_orbitals=2, num_closed_orbitals=0),
        method=method,
        converger=converger,
    )
    with scf.session() as s:
        r = casscf.run(s)
    assert method.called
    assert converger.called
    assert converger.hook_called
    assert np.isclose(r.energy, -1.0, atol=1e-12)
