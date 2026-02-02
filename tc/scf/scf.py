from .protocol import SCFMethod, is_dft, GuessFn, SCFResult
from .hook import HookRegistry, Ref
from .diis import DIIS
from .session import SCFSession
from .util import Tabulator, time_integral
from terachem_util.system import System
from terachem_util.integral import IntWrapper, IntOptions, use_integral
from terachem_util.typing import NDArrayf64, FockLike

from attrs import define, evolve, Factory, field

import logging
from contextlib import contextmanager
from typing import cast, Any, Iterator

logger = logging.getLogger(__name__)


@define
class SCF[FockT: FockLike, DIISFockT: FockLike]:
    """Framework for self-consistent field methods."""

    mol: System
    basis: str
    method: SCFMethod[FockT, DIISFockT]
    external_methods: list[Any] = Factory(list)
    diis: DIIS[DIISFockT] = Factory(DIIS)
    guess_fn: GuessFn[FockT] | None = None
    intopts: IntOptions = Factory(IntOptions)
    conv_thre: float = 1.0e-6
    max_iter: int = 100
    timing: bool = False
    intw: IntWrapper = field(init=False)
    _hooks: HookRegistry = field(init=False, factory=HookRegistry)

    def __attrs_post_init__(self):
        assert self.max_iter > 0, "max_iter must be positive"
        self._hooks.register(self.method)
        for em in self.external_methods:
            self._hooks.register(em)

    def _scf_cycle(
        self,
        den: FockT,
        hcore: NDArrayf64,
        s: NDArrayf64,
        x: NDArrayf64,
        e_nuc: float,
        cycle: int,
        tab: Tabulator,
    ) -> tuple[SCFResult[FockT], float]:
        """Perform one SCF cycle."""
        fock, energy = self.method.build_fock(self.intw, den, hcore, return_energy=True)
        energy += e_nuc

        with tab.add_timing("t_diis"):
            fock_d, error = self.method.prepare_diis(fock, den, s, x, cycle)
            self.diis.add_iteration(fock_d, error)
            drms = self.diis.get_latest_drms()
            fock_p = self.diis.extrapolate_fock()

        with tab.add_timing("t_diag"):
            den_p, eps, mo_coeff = self.method.fock2density(fock_p, x, cycle)

        return SCFResult(
            energy=energy, fock=fock, den=den_p, mo_energy=eps, mo_coeff=mo_coeff
        ), drms

    def run(self) -> SCFResult[FockT]:
        with self.session() as session:
            return session.r

    @contextmanager
    def session(self) -> Iterator[SCFSession[FockT]]:
        guess_fn = self.guess_fn or default_guess
        guess = guess_fn(self.mol, self.basis, self.method)
        with use_integral(
            self.mol, self.basis, dft=is_dft(self.method), opts=self.intopts
        ) as self.intw:
            yield SCFSession(
                self.mol, self.method, self.intw, self._hooks, lambda: self._run(guess)
            )

    def _run(self, guess: FockT | None = None) -> SCFResult[FockT]:
        tab = Tabulator()
        tab.add_field(
            iter=("Iter", "{:5d}"),
            drms=("DIIS error", "{:13.10f}"),
            de=("dE", "{:16.10f}"),
            e=("Energy", "{:16.10f}"),
            t=("Time", "{:5.2f}"),
        )
        if self.timing:
            tab.add_field(t_diis=("DIIS", "{:5.2f}"), t_diag=("Diag", "{:5.2f}"))
            self.intw = time_integral(self.intw, tab, self.method)
        self._hooks.hook_scf_prerun(tab)

        e_nuc_ref = Ref(self.intw.nn_repulsion())
        hcore = self.intw.build_hcore()
        s, x = self.intw.compute_overlap()
        self._hooks.hook_scf_preloop(self.intw, e_nuc_ref, hcore, s, x)
        e_nuc = e_nuc_ref.value

        den = guess
        if den is None:
            den = _hcore_guess(hcore, x, self.method)
        self.diis.reset()
        energy_prev = 0.0
        r = cast(SCFResult[FockT], None)
        logger.info(tab.sprint_header())
        for cycle in range(1, self.max_iter + 1):
            with tab.add_timing("t"):
                r, drms = self._scf_cycle(den, hcore, s, x, e_nuc, cycle, tab)
            tab.add_value(iter=cycle, drms=drms, de=r.energy - energy_prev, e=r.energy)
            logger.info(tab.sprint())
            if drms < self.conv_thre:
                r = evolve(r, converged=True)
                break
            energy_prev = r.energy
            den = r.den
        else:
            logger.warning(f"SCF did not converge after {self.max_iter} cycles")

        return r


def default_guess[FockT: FockLike](
    mol: System, basis: str, method: SCFMethod[FockT, Any]
) -> FockT | None:
    from ..guess import hcore_guess, sad_guess

    if len(mol.atm_names) == 1:
        return hcore_guess(mol, basis, method)
    return sad_guess(mol, basis, method)


def _hcore_guess[FockT: FockLike](
    hcore: NDArrayf64, x: NDArrayf64, method: SCFMethod[FockT, Any]
) -> FockT:
    fock = hcore
    if not method.restricted:
        fock = (hcore, hcore)
    den, _, _ = method.fock2density(fock, x, 0)
    return den
