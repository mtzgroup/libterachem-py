from .ci.protocol import CISolver
from .protocol import CASSCFResult, PreCASSCFData
from terachem_util.integral import IntWrapper
from terachem_util.system import System
from terachem_util.typing import NDArrayf64

from attrs import define

from functools import cached_property
from typing import Callable


@define(slots=False)
class CASSCFSession:
    mol: System
    method: CISolver
    intw: IntWrapper
    pre_data: PreCASSCFData
    _run: Callable[[], CASSCFResult]

    @cached_property
    def result(self) -> CASSCFResult:
        return self._run()

    def energy(self) -> float:
        return self.result.energy

    def gradient(self, target=None) -> NDArrayf64:
        from .gradient import gradient

        return gradient(self, target)
