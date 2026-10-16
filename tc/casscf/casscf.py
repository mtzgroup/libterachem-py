from .hook import HookRegistry
from .orbitals import reorder_orbitals, reorthogonalize_blockwise
from .integrals import build_casscf_integrals
from .ci.util import pack_active_space_info
from .ci.protocol import CISolver, CIResult
from .converger import TwoStep, CASSCFConverger
from .converger.protocol import CASSCFConvergerContext
from .session import CASSCFSession
from .integrals import CASSCFIntegrals
from .protocol import (
    ActiveSpace,
    CASSCFResult,
    CASSCFRuntime,
    MOPartition,
    OrbitalGuessFn,
    PreCASSCFData,
)
from tc.scf.session import SCFSession
from tc.scf.util import Tabulator
from terachem_util.integral import IntWrapper, IntegralLayer, stack_layers
from terachem_util.typing import NDArrayf64

from attrs import define, Factory, field, evolve
import logging
from contextlib import contextmanager
from collections.abc import Iterator
from typing import Any, cast

logger = logging.getLogger(__name__)


def scf_orbitals(
    scf_session: SCFSession[Any, NDArrayf64],
) -> tuple[NDArrayf64, NDArrayf64]:
    r = scf_session.result
    return r.mo_coeff, r.mo_energy


@define
class CASSCF:
    active_space: ActiveSpace
    method: CISolver
    converger: CASSCFConverger = Factory(TwoStep)
    guess_fn: OrbitalGuessFn = scf_orbitals
    integral_layers: list[IntegralLayer] = Factory(list)
    max_macro_iter: int = 50
    _hooks: HookRegistry = field(init=False, factory=HookRegistry)

    def __attrs_post_init__(self) -> None:
        self._hooks.register(self.method)
        self._hooks.register(self.converger)

    def run(self, session: SCFSession[Any, NDArrayf64]) -> CASSCFResult:
        with self.session(session) as casscf_session:
            return casscf_session.result

    @contextmanager
    def session(
        self, scf_session: SCFSession[Any, NDArrayf64]
    ) -> Iterator[CASSCFSession]:
        pre = scf_session.prescf_data
        mol = scf_session.mol
        assert scf_session.method.restricted, (
            "CASSCF supports restricted SCF references only"
        )
        mo_coeff, mo_energy = self.guess_fn(scf_session)
        runtime, mo = self.prepare_initial_orbitals(mo_coeff, mo_energy, pre.s)
        pre_data = PreCASSCFData(
            hcore=pre.hcore,
            e_nuc=pre.e_nuc,
            overlap=pre.s,
            mo=mo,
        )
        active_space_info = pack_active_space_info(mo, mol)
        with (
            stack_layers(scf_session.intw, *self.integral_layers) as intw,
            self.method.use(active_space_info, mo),
        ):
            yield CASSCFSession(
                mol,
                self.method,
                intw,
                pre_data,
                lambda: self._run_macro_loop(intw, pre_data, runtime),
            )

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
        pre_data: PreCASSCFData,
        runtime: CASSCFRuntime,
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
        converged = False

        self.converger.reset()
        integrals, ci = cast(CASSCFIntegrals, None), cast(CIResult, None)
        ctx = CASSCFConvergerContext(
            intw=intw, overlap=pre_data.overlap, mo=pre_data.mo
        )
        for cycle in range(1, self.max_macro_iter + 1):
            with tab.add_timing("t"):
                integrals = build_casscf_integrals(
                    intw, pre_data.mo, runtime.mo_coeff, pre_data.hcore, pre_data.e_nuc
                )
                ci = self.method.solve(integrals, runtime.mo_energy)
                sa_energy = ci.sa_energy
                de = sa_energy - energy_prev
                cr = self.converger.step(ctx, runtime, integrals, ci, de, cycle, tab)

            tab.add_value(iter=cycle, de=de, e=sa_energy)
            logger.info(tab.sprint())

            converged = cr.converged
            if converged or cycle == self.max_macro_iter:
                break

            runtime = evolve(runtime, mo_coeff=cr.mo_coeff)
            energy_prev = sa_energy

        if not converged:
            logger.warning(
                f"CASSCF did not converge after {self.max_macro_iter} macro iterations"
            )

        return CASSCFResult(
            energy=ci.sa_energy,
            runtime=runtime,
            integrals=integrals,
            ci_result=ci,
            converged=converged,
        )
