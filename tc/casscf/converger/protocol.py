from ..protocol import CASSCFRuntime, MOPartition
from terachem_util.typing import NDArrayf64

from attrs import frozen

from typing import Protocol, TYPE_CHECKING


if TYPE_CHECKING:
    from ..ci.protocol import CIResult
    from ..integrals import CASSCFIntegrals
    from tc.scf.util import Tabulator
    from terachem_util.integral import IntWrapper


@frozen
class ConvergerResult:
    mo_coeff: NDArrayf64
    converged: bool


@frozen
class CASSCFConvergerContext:
    intw: "IntWrapper"
    overlap: NDArrayf64
    mo: MOPartition


class CASSCFConverger(Protocol):
    def reset(self) -> None: ...

    def step(
        self,
        ctx: CASSCFConvergerContext,
        runtime: CASSCFRuntime,
        integrals: "CASSCFIntegrals",
        ci_result: "CIResult",
        delta_energy: float,
        cycle: int,
        tab: "Tabulator",
    ) -> ConvergerResult: ...
