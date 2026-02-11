from terachem_util.typing import FockLike, NDArrayf64
from ..protocol import SCFMethod
from ..util import Tabulator

from attrs import define

from typing import Protocol


@define(frozen=True)
class SCFState[FT: FockLike, EFT: FockLike]:
    den: FT
    mo_energy: EFT
    mo_coeff: EFT
    converged: bool


class SCFConverger[FockT: FockLike, EffFockT: FockLike](Protocol):
    def reset(self) -> None: ...

    def step(
        self,
        method: SCFMethod[FockT, EffFockT],
        fock: FockT,
        den: FockT,
        s: NDArrayf64,
        x: NDArrayf64,
        cycle: int,
        tab: Tabulator,
    ) -> SCFState[FockT, EffFockT]: ...
