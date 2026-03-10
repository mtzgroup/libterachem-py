from .protocol import SCFMethod, is_dft, GuessFn, SCFResult, SCFContext, PreSCFData
from .hook import HookRegistry
from .converger import SCFConverger, DIIS
from .session import SCFSession
from .util import Tabulator, time_integral
from terachem_util.system import System
from terachem_util.integral import IntWrapper, IntOptions, use_integral
from terachem_util.typing import NDArrayf64, FockLike

from attrs import define, Factory, field, asdict

import logging
from contextlib import contextmanager
from typing import cast, Any, Iterator

logger = logging.getLogger(__name__)


@define
class SCF[FockT: FockLike, EffFockT: FockLike]:
    """Framework for self-consistent field methods."""

    mol: System
    basis: str
    method: SCFMethod[FockT, EffFockT]
    external_methods: list[Any] = Factory(list)
    converger: SCFConverger[FockT, EffFockT] = Factory(DIIS)
    guess_fn: GuessFn[FockT] | None = None
    intopts: IntOptions = Factory(IntOptions)
    max_iter: int = 100
    timing: bool = False
    intw: IntWrapper = field(init=False)
    _hooks: HookRegistry = field(init=False, factory=HookRegistry)

    def __attrs_post_init__(self):
        assert self.max_iter > 0, "max_iter must be positive"
        self._hooks.register(self.method)
        for em in self.external_methods:
            self._hooks.register(em)
        self._hooks.register(self.converger)

    def run(self) -> SCFResult[FockT, EffFockT]:
        with self.session() as session:
            return session.result

    @contextmanager
    def session(self) -> Iterator[SCFSession[FockT, EffFockT]]:
        guess_fn = self.guess_fn or default_guess
        guess = guess_fn(self.mol, self.basis, self.method)
        with use_integral(
            self.mol, self.basis, dft=is_dft(self.method), opts=self.intopts
        ) as self.intw:
            yield SCFSession(
                self.mol, self.method, self.intw, self._hooks, lambda: self._run(guess)
            )

    def _run(
        self, guess: FockT | None = None
    ) -> tuple[PreSCFData, SCFResult[FockT, EffFockT]]:
        tab = Tabulator()
        tab.add_field(
            iter=("Iter", "{:5d}"),
            de=("dE", "{:16.10f}"),
            e=("Energy", "{:16.10f}"),
            t=("Time", "{:5.2f}"),
        )
        self._hooks.hook_scf_prerun(tab)
        if self.timing:
            self.intw = time_integral(self.intw, tab, self.method)

        e_nuc = self.intw.nn_repulsion()
        hcore = self.intw.build_hcore()
        s, x = self.intw.compute_overlap()
        pre = PreSCFData(e_nuc, hcore, s, x)
        self._hooks.hook_scf_preloop(self.intw, pre)

        den = guess
        if den is None:
            den = _hcore_guess(pre.hcore, pre.x, self.method)
        self.converger.reset()
        ctx = SCFContext(method=self.method, s=pre.s, x=pre.x)
        energy_prev = 0.0
        r = cast(SCFResult[FockT, EffFockT], None)
        logger.info(tab.sprint_header())
        for cycle in range(1, self.max_iter + 1):
            with tab.add_timing("t"):
                fock, energy = self.method.build_fock(self.intw, den, pre.hcore)
                energy += pre.e_nuc
                cr = self.converger.step(ctx, fock, energy, den, cycle, tab)
                den_p = self.method.build_density(cr.mo_coeff, cycle)
            r = SCFResult(energy=energy, fock=fock, den=den_p, **asdict(cr))
            tab.add_value(iter=cycle, de=energy - energy_prev, e=energy)
            self._hooks.hook_scf_poststep(r, tab)
            logger.info(tab.sprint())
            if r.converged:
                break
            energy_prev = energy
            den = r.den
        else:
            logger.warning(f"SCF did not converge after {self.max_iter} cycles")

        return pre, r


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
    _, mo_coeff = method.diagonalize(fock, x)
    den = method.build_density(mo_coeff, 0)
    return den
