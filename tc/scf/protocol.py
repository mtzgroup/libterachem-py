from terachem_util.integral import IntWrapper
from terachem_util.system import System
from terachem_util.typing import NDArrayf64, FockLike

from attrs import define

from typing import Protocol, NamedTuple
from typing import ClassVar, TypeGuard, Any, runtime_checkable


class FockBuilder[FockT: FockLike](Protocol):
    def build_fock(
        self,
        intw: IntWrapper,
        den: FockT,
        hcore: NDArrayf64,
        return_energy: bool = True,
        *,
        orbitals: FockT | None = None,
    ) -> tuple[FockT, float]:
        """Build Fock matrix/matrices from density/orbitals, and optionally compute energy."""
        ...


class FockConverter[FockT: FockLike, EffFockT: FockLike](Protocol):
    def resolve_occupation(self, n_alpha: int, n_beta: int) -> None:
        """Calculate orbital occupation from (n_alpha, n_beta) counts."""
        ...

    def effective_fock(
        self,
        fock: FockT,
        s: NDArrayf64,
        x: NDArrayf64,
        cycle: int,
    ) -> EffFockT:
        """Build effective Fock matrix."""
        ...

    def diagonalize(self, fock: EffFockT, x: NDArrayf64) -> tuple[EffFockT, EffFockT]:
        """Diagonalize Fock matrix and return (mo_energy, mo_coeff)."""
        ...

    def density_factor(self, mo_coeff: EffFockT, cycle: int) -> FockT:
        """Get occupation-weighted occupied MO coefficients."""
        ...


class SCFMethod[FockT: FockLike, EffFockT: FockLike](
    FockBuilder[FockT],
    FockConverter[FockT, EffFockT],
    Protocol,
):
    restricted: ClassVar[bool]
    closed_shell: ClassVar[bool]


class FunctionalInitFn(Protocol):
    def __call__(self, *, polarized: bool) -> None: ...


@define
class KParams:
    fr: float = 0.0
    lr: float = 0.0
    omega: float = 0.0

    def __bool__(self):
        return self.fr > 0.0 or self.lr > 0.0


@define(frozen=True)
class DFTSpec:
    setup_functionals: FunctionalInitFn
    k_params: KParams


class DFTLike(Protocol):
    setup_functionals: FunctionalInitFn
    k_params: KParams
    with_xc: ClassVar[bool] = True


def is_dft(method: SCFMethod[Any, Any]) -> TypeGuard[DFTLike]:
    return hasattr(method, "with_xc")


class SCFContext[FT: FockLike, EFT: FockLike](NamedTuple):
    method: SCFMethod[FT, EFT]
    s: NDArrayf64
    x: NDArrayf64


@define
class PreSCFData:
    e_nuc: float
    hcore: NDArrayf64
    s: NDArrayf64
    x: NDArrayf64


@runtime_checkable
class GuessFn[FockT: FockLike](Protocol):
    def guess(
        self, mol: System, basis: str, method: SCFMethod[FockT, Any]
    ) -> FockT: ...


@runtime_checkable
class GuessIntFn[FockT: FockLike](Protocol):
    def guess_int(
        self, intw: IntWrapper, pre: PreSCFData, method: SCFMethod[FockT, Any]
    ) -> FockT: ...


@define(frozen=True)
class SCFResult[FT: FockLike, EFT: FockLike]:
    energy: float
    fock: FT
    den: FT
    mo_energy: EFT
    mo_coeff: EFT
    converged: bool = False
