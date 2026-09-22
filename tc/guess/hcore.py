from ..scf.protocol import SCFMethod, PreSCFData
from terachem_util.linalg import gram
from terachem_util.typing import FockLike, NDArrayf64

from typing import Any


class HCoreGuess[FockT: FockLike]:
    def guess_int(self, intw, pre: PreSCFData, method: SCFMethod[FockT, Any]) -> FockT:
        return _hcore_guess(pre.hcore, pre.x, method)


hcore_guess = HCoreGuess()


def _hcore_guess[FockT: FockLike](
    hcore: NDArrayf64, x: NDArrayf64, method: SCFMethod[FockT, Any]
) -> FockT:
    fock = hcore
    if not method.restricted:
        fock = (hcore, hcore)
    _, mo_coeff = method.diagonalize(fock, x)
    return gram(method.density_factor(mo_coeff, 0))
