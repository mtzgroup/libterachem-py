from .sad_sa import spherical_average_sad_cart
from .hcore import hcore_guess
from ..scf.converger import DIIS, SCFConverger
from ..scf.scf import SCF
from ..scf.hf import uhf, RHFConverter, UHFConverter, ROHFConverter
from ..scf.protocol import SCFMethod
from terachem_util.system import System
from terachem_util.basis import BasisInfo, BasisSpec
from terachem_util.data import ground_state_spin, atomic_numbers
from terachem_util.integral import IntOptions, IntegralBase
from terachem_util.typing import NDArrayf64, NDArrayf64pair, FockLike

import numpy as np

import logging
from contextlib import contextmanager
from functools import singledispatch
from typing import Any

logger = logging.getLogger(__name__)


# NOTE: Currently the results slightly differ from TeraChem, due to an unknown
# difference between our UHF and TeraChem SAD guess's copy-pasted UHF.
class SadGuess[FockT: FockLike]:
    def guess(
        self,
        mol: System,
        basis: BasisSpec,
        method: SCFMethod[FockT, Any],
        integral_base: IntegralBase,
    ) -> FockT:
        atoms = mol.atm_names
        bi = BasisInfo.from_basis_file(basis.name, atoms)
        dms = {
            a: atomic_density(a, basis, uhf(), integral_base)
            for a in sorted(set(atoms))
        }
        return _sad_guess(method, dms, bi, atoms)


sad_guess = SadGuess()


@singledispatch
def _sad_guess[FockT: FockLike](
    method: SCFMethod[FockT, Any],
    dms: dict[str, NDArrayf64pair],
    bi: BasisInfo,
    atoms: list[str],
) -> FockT:
    raise ValueError(f"Unsupported method: {method.__class__.__name__}")


@_sad_guess.register(RHFConverter)
def _sad_guess_closed_shell(
    method: SCFMethod[NDArrayf64, Any],
    dms: dict[str, NDArrayf64pair],
    bi: BasisInfo,
    atoms: list[str],
) -> NDArrayf64:
    nao = bi.nao_cart
    d0 = np.zeros((nao, nao), dtype=np.float64)
    for atmi, ranges_atm in enumerate(bi.ranges_atom_cart):
        to_atom = np.concatenate(ranges_atm)
        da, db = dms[atoms[atmi]]
        d0[np.ix_(to_atom, to_atom)] = da + db
    return d0


@_sad_guess.register(UHFConverter)
@_sad_guess.register(ROHFConverter)
def _sad_guess_open_shell(
    method: SCFMethod[NDArrayf64pair, Any],
    dms: dict[str, NDArrayf64pair],
    bi: BasisInfo,
    atoms: list[str],
) -> NDArrayf64pair:
    nao = bi.nao_cart
    da0 = np.zeros((nao, nao), dtype=np.float64)
    db0 = np.zeros((nao, nao), dtype=np.float64)
    for atmi, ranges_atm in enumerate(bi.ranges_atom_cart):
        to_atom = np.concatenate(ranges_atm)
        da, db = dms[atoms[atmi]]
        d = (da + db) / 2
        da0[np.ix_(to_atom, to_atom)] = d
        db0[np.ix_(to_atom, to_atom)] = d
    return da0, db0


def atomic_density(
    atom_symbol: str,
    basis: BasisSpec,
    method: SCFMethod[NDArrayf64pair, Any],
    integral_base: IntegralBase,
    *,
    charge: int = 0,
    converger: SCFConverger | None = None,
) -> NDArrayf64pair:
    """Spherically averaged (alpha, beta) density of a free atom."""
    spin = nearest_valid_atomic_multiplicity(atom_symbol, charge)
    atom_mol = System(
        [atom_symbol],
        np.array([[0, 0, 0]], dtype=np.float64),
        net_charge=charge,
        multiplicity=spin,
    )
    intopts = IntOptions().double()
    scf = SCF(
        atom_mol,
        basis=basis,
        method=method,
        converger=converger or DIIS(),
        guess_fn=hcore_guess,
        intopts=intopts,
        integral_base=integral_base,
    )
    with suppress_scf_logger():
        r = scf.run()
    da, db = r.den
    shells = scf.intw.bi.ranges_atom_cart[0]
    da = spherical_average_sad_cart(da, shells)
    db = spherical_average_sad_cart(db, shells)
    return da, db


def nearest_valid_atomic_multiplicity(atom_symbol: str, charge: int) -> int:
    preferred = ground_state_spin[atomic_numbers[atom_symbol]]
    if charge == 0:
        return preferred + 1
    n_electrons = atomic_numbers[atom_symbol] - charge
    valid = list(range(n_electrons % 2, n_electrons + 1, 2))
    return min(valid, key=lambda mult: (abs(mult - preferred), mult)) + 1


@contextmanager
def suppress_scf_logger():
    logger_tc, logger_util = logging.getLogger("tc"), logging.getLogger("terachem_util")
    logger_tc_level, logger_util_level = logger_tc.level, logger_util.level
    logger_tc.setLevel(logging.WARNING)
    logger_util.setLevel(logging.WARNING)
    try:
        yield
    finally:
        logger_tc.setLevel(logger_tc_level)
        logger_util.setLevel(logger_util_level)
