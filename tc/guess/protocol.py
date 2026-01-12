from ..scf.protocol import SCFMethod
from terachem_util.system import System
from terachem_util.typing import FockLike

from typing import Callable, Any

type GuessFn[FockT: FockLike] = Callable[
    [System, str, SCFMethod[FockT, Any]], FockT | None
]
