from ..protocol import MOPartition
from terachem_util.typing import NDArrayf64
from terachem_box.types.cibox import ActiveSpaceInfo

from attrs import frozen

from enum import IntEnum
from contextlib import AbstractContextManager
from typing import Protocol


@frozen
class CIResult:
    state_energies: NDArrayf64
    ci_vectors: NDArrayf64
    opdm: NDArrayf64
    tpdm: NDArrayf64
    state_weights: NDArrayf64
    sa_energy: float


class SpinMultiplicity(IntEnum):
    SINGLET = 1
    DOUBLET = 2
    TRIPLET = 3
    QUARTET = 4
    QUINTET = 5
    SEXTET = 6
    SEPTET = 7


type RootSpaces = dict[SpinMultiplicity, int]


class CIIntegrals(Protocol):
    @property
    def h_frz(self) -> NDArrayf64: ...
    @property
    def e_core(self) -> float: ...
    @property
    def v_tuvw(self) -> NDArrayf64: ...


class CISolver(Protocol):
    def use(
        self,
        active_space_info: ActiveSpaceInfo,
        mo: MOPartition,
    ) -> AbstractContextManager[None]: ...

    def solve(
        self,
        integrals: CIIntegrals,
        mo_energy: NDArrayf64,
    ) -> CIResult: ...
