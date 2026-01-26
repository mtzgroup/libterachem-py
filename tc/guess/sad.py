from .sad_sa import spherical_average_sad_cart
from .hcore import hcore_guess
from ..scf.diis import DIIS
from ..scf.scf import SCF
from ..scf.hf import uhf
from ..scf.protocol import SCFMethod
from terachem_util.system import System
from terachem_util.basis import BasisInfo
from terachem_util.data import ground_state_spin, atomic_numbers
from terachem_util.integral import IntOptions
from terachem_util.typing import NDArrayf64, FockLike

import numpy as np

import logging
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)


# NOTE: Currently the results slightly differ from TeraChem, due to an unknown
# difference between our UHF and TeraChem SAD guess's copy-pasted UHF.
def sad_guess[FockT: FockLike](
    mol: System, basis: str, method: SCFMethod[FockT, Any]
) -> FockT:
    atoms = mol.atm_names
    atoms_unique = sorted(set(atoms))
    dms_unique = {}
    for atom in atoms_unique:
        da, db = atomic_uhf_density(atom, basis)
        if method.closed_shell:
            dms_unique[atom] = da + db
        else:
            da = db = (da + db) / 2
            dms_unique[atom] = (da, db)

    bi = BasisInfo.from_basis_file(basis, atoms)
    nao = bi.nao_cart
    if method.closed_shell:
        d0 = np.zeros((nao, nao), dtype=np.float64)
        for atmi, ranges_atm in enumerate(bi.ranges_atom_cart):
            to_atom = np.concatenate(ranges_atm)
            d0[np.ix_(to_atom, to_atom)] = dms_unique[atoms[atmi]]
        return d0  # type: ignore
    else:
        da0 = np.zeros((nao, nao), dtype=np.float64)
        db0 = np.zeros((nao, nao), dtype=np.float64)
        for atmi, ranges_atm in enumerate(bi.ranges_atom_cart):
            to_atom = np.concatenate(ranges_atm)
            da, db = dms_unique[atoms[atmi]]
            da0[np.ix_(to_atom, to_atom)] = da
            db0[np.ix_(to_atom, to_atom)] = db
        return (da0, db0)  # type: ignore


def atomic_uhf_density(
    atom_symbol: str, basis: str, charge: int = 0
) -> tuple[NDArrayf64, NDArrayf64]:
    spin = ground_state_spin[atomic_numbers[atom_symbol]] + 1
    atom_mol = System(
        [atom_symbol],
        np.array([[0, 0, 0]], dtype=np.float64),
        net_charge=charge,
        multiplicity=spin,
    )
    intopts = IntOptions(thresp=0.0, thredp=0.0)
    scf = SCF(
        atom_mol,
        basis=basis,
        method=uhf(atom_mol),
        diis=DIIS(),
        guess_fn=hcore_guess,
        intopts=intopts,
    )
    with suppress_scf_logger():
        r = scf.run()
    da, db = r.den
    da = spherical_average_sad_cart(da, scf.intw.bi)
    db = spherical_average_sad_cart(db, scf.intw.bi)
    return (da, db)


@contextmanager
def suppress_scf_logger():
    scf_logger = logging.getLogger("tc.scf.scf")
    scf_logger_level = scf_logger.level
    scf_logger.setLevel(logging.WARNING)
    yield
    scf_logger.setLevel(scf_logger_level)
