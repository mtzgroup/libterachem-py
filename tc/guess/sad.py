from .sad_sa import spherical_average_sad_cart
from .hcore import hcore_guess
from ..scf.converger import DIIS
from ..scf.scf import SCF
from ..scf.hf import uhf, RHFConverter, UHFConverter, ROHFConverter
from ..scf.protocol import SCFMethod
from terachem_util.system import System
from terachem_util.basis import BasisInfo
from terachem_util.data import ground_state_spin, atomic_numbers
from terachem_util.integral import IntOptions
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
    def guess(self, mol: System, basis: str, method: SCFMethod[FockT, Any]) -> FockT:
        atoms = mol.atm_names
        bi = BasisInfo.from_basis_file(basis, atoms)
        return _sad_guess(method, basis, bi, atoms)


sad_guess = SadGuess()


@singledispatch
def _sad_guess[FockT: FockLike](
    method: SCFMethod[FockT, Any], basis: str, bi: BasisInfo, atoms: list[str]
) -> FockT:
    raise ValueError(f"Unsupported method: {method.__class__.__name__}")


@_sad_guess.register(RHFConverter)
def _sad_guess_closed_shell(
    method: SCFMethod[NDArrayf64, Any], basis: str, bi: BasisInfo, atoms: list[str]
) -> NDArrayf64:
    atoms_unique = sorted(set(atoms))
    dms_unique = {}
    for atom in atoms_unique:
        da, db = atomic_uhf_density(atom, basis)
        dms_unique[atom] = da + db
    nao = bi.nao_cart
    d0 = np.zeros((nao, nao), dtype=np.float64)
    for atmi, ranges_atm in enumerate(bi.ranges_atom_cart):
        to_atom = np.concatenate(ranges_atm)
        d0[np.ix_(to_atom, to_atom)] = dms_unique[atoms[atmi]]
    return d0


@_sad_guess.register(UHFConverter)
@_sad_guess.register(ROHFConverter)
def _sad_guess_open_shell(
    method: SCFMethod[NDArrayf64pair, Any], basis: str, bi: BasisInfo, atoms: list[str]
) -> NDArrayf64pair:
    atoms_unique = sorted(set(atoms))
    dms_unique = {}
    for atom in atoms_unique:
        da, db = atomic_uhf_density(atom, basis)
        da = db = (da + db) / 2
        dms_unique[atom] = (da, db)
    nao = bi.nao_cart
    da0 = np.zeros((nao, nao), dtype=np.float64)
    db0 = np.zeros((nao, nao), dtype=np.float64)
    for atmi, ranges_atm in enumerate(bi.ranges_atom_cart):
        to_atom = np.concatenate(ranges_atm)
        da, db = dms_unique[atoms[atmi]]
        da0[np.ix_(to_atom, to_atom)] = da
        db0[np.ix_(to_atom, to_atom)] = db
    return da0, db0


def atomic_uhf_density(
    atom_symbol: str, basis: str, charge: int = 0
) -> tuple[NDArrayf64, NDArrayf64]:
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
        method=uhf(atom_mol),
        converger=DIIS(),
        guess_fn=hcore_guess,
        intopts=intopts,
    )
    with suppress_scf_logger():
        r = scf.run()
    da, db = r.den
    da = spherical_average_sad_cart(da, scf.intw.bi)
    db = spherical_average_sad_cart(db, scf.intw.bi)
    return (da, db)


def nearest_valid_atomic_multiplicity(atom_symbol: str, charge: int) -> int:
    preferred = ground_state_spin[atomic_numbers[atom_symbol]]
    if charge == 0:
        return preferred + 1
    n_electrons = atomic_numbers[atom_symbol] - charge
    valid = list(range(n_electrons % 2, n_electrons + 1, 2))
    return min(valid, key=lambda mult: (abs(mult - preferred), mult)) + 1


@contextmanager
def suppress_scf_logger():
    scf_logger = logging.getLogger("tc.scf.scf")
    scf_logger_level = scf_logger.level
    scf_logger.setLevel(logging.WARNING)
    yield
    scf_logger.setLevel(scf_logger_level)
