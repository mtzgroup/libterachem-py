from .hook import HookRegistry
from .orbitals import reorder_orbitals, reorthogonalize_blockwise
from .integrals import build_casscf_integrals
from .ci import CISolver, pack_active_space_info
from .converger import TwoStep, CASSCFConverger, CASSCFConvergerContext
from .protocol import (
    ActiveSpace,
    CASSCFResult,
    CASSCFRuntime,
    MOPartition,
)
from tc.scf.session import SCFSession
from tc.scf.util import Tabulator
from terachem_util.integral import IntWrapper
from terachem_util.system import System
from terachem_util.typing import NDArrayf64

from attrs import define, Factory, field, evolve
import numpy as np
import logging
from typing import Any

logger = logging.getLogger(__name__)


@define
class CASSCF:
    active_space: ActiveSpace
    method: CISolver
    converger: CASSCFConverger = Factory(TwoStep)
    max_macro_iter: int = 50
    _hooks: HookRegistry = field(init=False, factory=HookRegistry)

    def __attrs_post_init__(self) -> None:
        self._hooks.register(self.method)
        self._hooks.register(self.converger)

    def run(self, session: SCFSession[Any, NDArrayf64]) -> CASSCFResult:
        pre, r = session.prescf_data, session.result
        mol, intw = session.mol, session.intw
        assert session.method.restricted, (
            "CASSCF supports restricted SCF references only"
        )
        runtime, mo = self.prepare_initial_orbitals(r.mo_coeff, r.mo_energy, pre.s)
        return self._run_macro_loop(intw, mol, pre.hcore, pre.e_nuc, pre.s, runtime, mo)

    def prepare_initial_orbitals(
        self,
        mo_coeff: NDArrayf64,
        mo_energy: NDArrayf64,
        overlap: NDArrayf64,
    ) -> tuple[CASSCFRuntime, MOPartition]:
        mo = MOPartition(
            n_closed=self.active_space.num_closed_orbitals,
            n_active=self.active_space.num_active_orbitals,
            nmo=mo_coeff.shape[1],
        )
        mo_coeff, mo_energy, _ = reorder_orbitals(
            mo_coeff, mo_energy, self.active_space
        )
        mo_coeff = reorthogonalize_blockwise(mo_coeff, overlap, mo)
        return CASSCFRuntime(mo_coeff, mo_energy), mo

    def _run_macro_loop(
        self,
        intw: IntWrapper,
        mol: System,
        hcore: NDArrayf64,
        e_nuc: float,
        overlap: NDArrayf64,
        runtime: CASSCFRuntime,
        mo: MOPartition,
    ) -> CASSCFResult:
        tab = Tabulator()
        tab.add_field(
            iter=("Iter", "{:5d}"),
            de=("dE", "{:16.10f}"),
            e=("CASSCF Energy", "{:16.10f}"),
            t=("Time", "{:5.2f}"),
        )
        self._hooks.hook_casscf_prerun(tab)
        logger.info(tab.sprint_header())

        energy_prev = 0.0
        sa_energy = np.inf
        state_energies: NDArrayf64 = np.array([np.nan])
        converged = False

        self.converger.reset()
        ctx = CASSCFConvergerContext(intw=intw, overlap=overlap, mo=mo)
        asi = pack_active_space_info(mo, mol)
        for cycle in range(1, self.max_macro_iter + 1):
            with tab.add_timing("t"):
                integrals = build_casscf_integrals(
                    intw, mo, runtime.mo_coeff, hcore, e_nuc
                )
                ci = self.method.solve(asi, integrals, runtime.mo_energy)
                sa_energy = ci.sa_energy
                de = sa_energy - energy_prev
                cr = self.converger.step(ctx, runtime, integrals, ci, de, cycle, tab)

            runtime = evolve(runtime, mo_coeff=cr.mo_coeff)
            state_energies = ci.state_energies

            tab.add_value(iter=cycle, de=de, e=sa_energy)
            logger.info(tab.sprint())

            converged = cr.converged
            if converged:
                break

            energy_prev = sa_energy

        else:
            logger.warning(
                f"CASSCF did not converge after {self.max_macro_iter} macro iterations"
            )

        return CASSCFResult(
            energy=sa_energy,
            state_energies=state_energies,
            mo_coeff=runtime.mo_coeff,
            mo_energy=runtime.mo_energy,
            converged=converged,
        )
