from terachem_util.typing import FockLike
from ..protocol import SCFContext
from ..util import Tabulator

from attrs import define

from typing import Protocol


@define(frozen=True)
class ConvergerResult[FT: FockLike, EFT: FockLike]:
    den: FT
    mo_energy: EFT
    mo_coeff: EFT
    converged: bool


class SCFConverger[FockT: FockLike, EffFockT: FockLike](Protocol):
    def reset(self) -> None: ...

    def step(
        self,
        ctx: SCFContext[FockT, EffFockT],
        fock: FockT,
        energy: float,
        den: FockT,
        cycle: int,
        tab: Tabulator,
    ) -> ConvergerResult[FockT, EffFockT]: ...
