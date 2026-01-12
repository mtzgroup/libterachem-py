from ..scf.protocol import SCFMethod
from terachem_util.system import System
from terachem_util.typing import FockLike

from typing import Any


def hcore_guess[FockT: FockLike](
    mol: System, basis: str, method: SCFMethod[FockT, Any]
) -> FockT | None:
    return None  # placeholder, activate the builtin hcore guess in SCF
