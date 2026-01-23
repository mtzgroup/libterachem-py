from .util import Tabulator
from terachem_util.integral import IntWrapper
from terachem_util.system import System
from terachem_util.typing import NDArrayf64, FockLike

from attrs import define

from typing import Protocol, runtime_checkable
from typing import ClassVar, Callable, Sequence, TypeGuard, Any


class FockBuilder[FockT: FockLike](Protocol):
    def build_fock(
        self,
        intw: IntWrapper,
        den: FockT,
        hcore: NDArrayf64,
        return_energy: bool = True,
    ) -> tuple[FockT, float]:
        """Build Fock matrix/matrices from density, and optionally compute energy."""
        ...


class FockConverter[FockT: FockLike, DIISFockT: FockLike](Protocol):
    def prepare_diis(
        self,
        fock: FockT,
        den: FockT,
        s: NDArrayf64,
        x: NDArrayf64,
        cycle: int,
    ) -> tuple[DIISFockT, DIISFockT]:
        """Prepare Fock and error matrices for DIIS."""
        ...

    def fock2density(
        self,
        fock: DIISFockT,
        x: NDArrayf64,
        cycle: int,
    ) -> tuple[FockT, FockT, FockT]:
        """Diagonalize Fock and build new density. Returns (density, mo_energy, mo_coeff)."""
        ...


class SCFMethod[FockT: FockLike, DIISFockT: FockLike](
    FockBuilder[FockT],
    FockConverter[FockT, DIISFockT],
    Protocol,
):
    restricted: ClassVar[bool]
    closed_shell: ClassVar[bool]


@define
class KParams:
    fr: float = 0.0
    lr: float = 0.0
    omega: float = 0.0

    def __bool__(self):
        return self.fr > 0.0 or self.lr > 0.0


class DFTLike(Protocol):
    functionals: Sequence[tuple[str, float] | tuple[str, float, float]]
    k_params: KParams
    with_xc: ClassVar[bool] = True


def is_dft(method: SCFMethod[Any, Any]) -> TypeGuard[DFTLike]:
    return hasattr(method, "with_xc")


type GuessFn[FockT: FockLike] = Callable[
    [System, str, SCFMethod[FockT, Any]], FockT | None
]


@runtime_checkable
class WithSCFHookPreRun(Protocol):
    def _scfhook_prerun(self, tab: Tabulator) -> None: ...


@define(frozen=True)
class SCFResult[FT: FockLike]:
    energy: float
    fock: FT
    den: FT
    mo_energy: FT
    mo_coeff: FT
    converged: bool = False
