from .protocol import (
    SCFMethod,
    is_dft,
    GuessFn,
    GuessIntFn,
    SCFResult,
    SCFContext,
    PreSCFData,
)
from .hook import HookRegistry, Ref
from .converger import SCFConverger, DIIS
from .session import SCFSession
from .incremental import incremental_jk, has_diffuse_functions
from .util import Tabulator, timed_integrals
from terachem_util.system import System
from terachem_util.basis import BasisSpec
from terachem_util.integral import (
    IntWrapper,
    IntOptions,
    IntegralBase,
    IntegralLayer,
    use_integral,
    chained,
)
from terachem_util.linalg import gram
from terachem_util.typing import FockLike

from attrs import define, Factory, field, asdict

import logging
from contextlib import contextmanager
from typing import cast, Any
from collections.abc import Iterator

logger = logging.getLogger(__name__)


@define
class SCF[FockT: FockLike, EffFockT: FockLike]:
    """Framework for self-consistent field methods."""

    mol: System
    basis: BasisSpec = field(converter=BasisSpec.of)
    method: SCFMethod[FockT, EffFockT]
    external_methods: list[Any] = Factory(list)
    converger: SCFConverger[FockT, EffFockT] = Factory(DIIS)
    guess_fn: GuessFn[FockT] | GuessIntFn[FockT] = Factory(
        lambda self: default_guess(self.mol), takes_self=True
    )
    intopts: IntOptions = Factory(IntOptions)
    integral_base: IntegralBase = use_integral
    integral_layers: list[IntegralLayer] = Factory(list)
    max_iter: int = 100
    incremental: bool | None = None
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
        base = self.integral_base
        self._hooks.hook_scf_prepare(self.mol, self.basis, self.method, base)
        guess = None
        if isinstance(self.guess_fn, GuessFn):
            guess = self.guess_fn.guess(self.mol, self.basis, self.method, base)
        xc = [self.method.use_functional] if is_dft(self.method) else []
        use_int = chained(base, *self.integral_layers, *xc)
        with use_int(self.mol, self.basis, opts=self.intopts) as self.intw:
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
        intw = self.intw
        e_nuc = intw.nn_repulsion()
        hcore = intw.build_hcore()
        s, x = intw.compute_overlap()
        pre = PreSCFData(e_nuc, hcore, s, x)
        self._hooks.hook_scf_postcore(intw, pre)

        self.method.resolve_occupation(*intw.bi.valence_spin(self.mol))
        if isinstance(self.guess_fn, GuessIntFn):
            guess = self.guess_fn.guess_int(intw, pre, self.method)
        assert guess is not None
        self._hooks.hook_scf_postguess(intw, pre, guess)

        if self.incremental or (
            self.incremental is None and not has_diffuse_functions(intw.bi)
        ):
            intw = incremental_jk(intw)
        if self.timing:
            intw = timed_integrals(intw, tab, self.method)

        den, orbitals = guess, None
        self.converger.reset()
        ctx = SCFContext(method=self.method, s=pre.s, x=pre.x)
        energy_prev = 0.0
        r = cast(SCFResult[FockT, EffFockT], None)
        logger.info(tab.sprint_header())
        for cycle in range(1, self.max_iter + 1):
            with tab.add_timing("t"):
                fock, energy = self.method.build_fock(
                    intw, den, pre.hcore, orbitals=orbitals
                )
                energy += pre.e_nuc
                cr = self.converger.step(ctx, fock, energy, den, cycle, tab)
                orb_p = self.method.density_factor(cr.mo_coeff, cycle)
                den_p = gram(orb_p)
            r = SCFResult(energy=energy, fock=fock, den=den_p, **asdict(cr))
            tab.add_value(iter=cycle, de=energy - energy_prev, e=energy)
            self._hooks.hook_scf_poststep(r, tab)
            logger.info(tab.sprint())
            if r.converged:
                break
            energy_prev = energy
            den, orbitals = r.den, orb_p
        else:
            logger.warning(f"SCF did not converge after {self.max_iter} cycles")

        r_ref = Ref(r)
        self._hooks.hook_scf_postrun(r_ref)
        return pre, r_ref.value


def default_guess[FockT: FockLike](mol: System) -> GuessFn[FockT] | GuessIntFn[FockT]:
    from ..guess import hcore_guess, sad_guess

    if len(mol.atm_names) == 1:
        return hcore_guess
    return sad_guess
