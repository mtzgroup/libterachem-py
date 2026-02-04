from terachem_util.typing import FockLike, NDArrayf64
from ..protocol import SCFMethod
from ..util import Tabulator

from attrs import define

from typing import Protocol, Any


@define(frozen=True)
class SCFState[FT: FockLike]:
    den: FT
    mo_energy: FT
    mo_coeff: FT
    converged: bool


class SCFConverger[FockT: FockLike](Protocol):
    def reset(self) -> None: ...

    def step(
        self,
        method: SCFMethod[FockT, Any],
        fock: FockT,
        den: FockT,
        s: NDArrayf64,
        x: NDArrayf64,
        cycle: int,
        tab: Tabulator,
    ) -> SCFState[FockT]: ...
