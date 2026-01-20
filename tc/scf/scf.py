from .protocol import SCFMethod, is_dft, GuessFn, WithSCFHookPreRun, SCFResult
from .diis import DIIS
from .session import SCFSession
from terachem_util.system import System
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64, FockLike

from attrs import define, evolve, Factory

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
    diis: DIIS[DIISFockT] = Factory(DIIS)
    guess_fn: GuessFn[FockT] | None = None
    intw: IntWrapper = Factory(IntWrapper)
    conv_thre: float = 1.0e-6
    max_iter: int = 100

    def __attrs_post_init__(self):
        assert self.max_iter > 0, "max_iter must be positive"

    def _scf_cycle(
        self,
        den: FockT,
        hcore: NDArrayf64,
        s: NDArrayf64,
        x: NDArrayf64,
        e_nuc: float,
        cycle: int,
    ) -> tuple[SCFResult[FockT], float]:
        """Perform one SCF cycle."""
        fock, energy = self.method.build_fock(self.intw, den, hcore, return_energy=True)
        energy += e_nuc

        fock_d, error = self.method.prepare_diis(fock, den, s, x, cycle)
        self.diis.add_iteration(fock_d, error)
        drms = self.diis.get_latest_drms()
        fock_p = self.diis.extrapolate_fock()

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
        with self.intw.use_for(self.mol, self.basis, dft=is_dft(self.method)):
            yield SCFSession(self.mol, self.method, self.intw, lambda: self._run(guess))

    def _run(self, guess: FockT | None = None) -> SCFResult[FockT]:
        if isinstance(self.method, WithSCFHookPreRun):
            self.method._scfhook_prerun()

        e_nuc = self.intw.nn_repulsion()
        hcore = self.intw.build_hcore()
        s, x = self.intw.compute_overlap()

        den = guess
        if den is None:
            den = _hcore_guess(hcore, x, self.method)
        self.diis.reset()
        energy_prev = 0.0
        r = cast(SCFResult[FockT], None)
        logger.info(" Iter   DIIS error         dE                Energy")
        for cycle in range(1, self.max_iter + 1):
            r, drms = self._scf_cycle(den, hcore, s, x, e_nuc, cycle)
            logger.info(
                f"  {cycle:2d}  {drms:13.10f}  {r.energy - energy_prev:16.10f}  {r.energy:16.10f}"
            )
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
