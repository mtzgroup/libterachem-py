from terachem_util.typing import NDArrayf64

from attrs import frozen

from enum import IntEnum
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from terachem_util.ci import ActiveSpaceInfo


@frozen
class CIResult:
    state_energies: NDArrayf64
    ci_vectors: NDArrayf64
    opdm: NDArrayf64
    tpdm: NDArrayf64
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
    def solve(
        self,
        active_space_info: "ActiveSpaceInfo",
        integrals: CIIntegrals,
        mo_energy: NDArrayf64,
    ) -> CIResult: ...
