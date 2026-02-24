from .hook import HookRegistry
from .protocol import SCFResult, SCFMethod, PreSCFData
from terachem_util.system import System
from terachem_util.integral import IntWrapper
from terachem_util.typing import FockLike, NDArrayf64

from attrs import define

from functools import cached_property
from typing import Callable


@define(slots=False)
class SCFSession[FockT: FockLike, EffFockT: FockLike]:
    mol: System
    method: SCFMethod[FockT, EffFockT]
    intw: IntWrapper
    hooks: HookRegistry
    _run: Callable[[], tuple[PreSCFData, SCFResult[FockT, EffFockT]]]

    @cached_property
    def data(self) -> tuple[PreSCFData, SCFResult[FockT, EffFockT]]:
        return self._run()

    @property
    def prescf_data(self) -> PreSCFData:
        return self.data[0]

    @property
    def result(self) -> SCFResult[FockT, EffFockT]:
        return self.data[1]

    def energy(self) -> float:
        return self.result.energy

    def gradient(self) -> NDArrayf64:
        from .gradient import gradient

        return gradient(self.intw, self.mol, self.method, self.result, self.hooks)
