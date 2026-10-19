from .grid.protocol import GridIntegrator
from ..system import System
from ..basis import BasisInfo, BasisSpecLike
from ..typing import NDArrayf64

from attrs import define, frozen, Factory, evolve

from contextlib import AbstractContextManager
from typing import Literal, Protocol, Self


type JKTerms = Literal["j", "k", "jk"]


def thre_all_or(default: float, *, scale: float = 1.0):
    return Factory(
        lambda self: (
            min(self.thre_all * scale, default)
            if self.thre_all is not None
            else default
        ),
        takes_self=True,
    )


@define
class IntOptions:
    thre_all: float | None = None
    pq_thre: float = thre_all_or(1e-15, scale=0.01)
    xtol: float = 1e-4
    omega: float | None = None
    grid_type: int = 1
    # Below are TeraChem kernel thresholds.
    w_thre: float = thre_all_or(1e-11)
    thre_oe: float = thre_all_or(1e-12, scale=0.1)
    thre_j: float = thre_all_or(1e-11)
    thre_k: float = thre_all_or(1e-11)
    thre_xc: float = thre_all_or(1e-11)  # known as B_THRE in TeraChem
    thre_jk_grad: float = thre_all_or(1e-11)
    thre_spdp: float = 1e-5
    thre_mmecp: float = 1e-5

    def double(self) -> Self:
        return evolve(self, thre_spdp=min(self.thre_j, self.thre_k))


@define(frozen=True)
class KParams:
    """Exact-exchange fractions, default to full HF exchange."""

    fr: float = 1.0
    lr: float = 0.0
    omega: float = 0.0

    def __bool__(self):
        return self.fr > 0.0 or self.lr > 0.0


class NNRepulsion(Protocol):
    def __call__(
        self, scale_full_range: float = 1.0, scale_long_range: float = 0.0
    ) -> float: ...


class NNRepulsionGrad(Protocol):
    def __call__(
        self,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> None: ...


class BuildHCore(Protocol):
    def __call__(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> NDArrayf64: ...


class OneeV(Protocol):
    def __call__(
        self,
        xyzq: NDArrayf64,
        hcore: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...


class HCoreGrad(Protocol):
    def __call__(
        self,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...


class OneeVGrad(Protocol):
    def __call__(
        self,
        xyzq: NDArrayf64,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...


class ComputeOverlap(Protocol):
    def __call__(self) -> tuple[NDArrayf64, NDArrayf64]: ...


class OverlapGrad(Protocol):
    def __call__(self, w: NDArrayf64, grad: NDArrayf64) -> None: ...


class JFock(Protocol):
    def __call__(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...


class JGrad(Protocol):
    def __call__(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...


class KFock(Protocol):
    def __call__(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
        *,
        symmetric_density: bool = True,
    ) -> None: ...


class KFockMO(Protocol):
    def __call__(
        self,
        orbitals_left: NDArrayf64,
        orbitals_right: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...


class KGrad(Protocol):
    def __call__(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        symmetric: bool,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...


class KGradMO(Protocol):
    def __call__(
        self,
        orbitals_left: NDArrayf64,
        orbitals_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...


class XCFock(Protocol):
    def __call__(
        self, density: NDArrayf64, fock: NDArrayf64
    ) -> tuple[float, float]: ...


class UXCFock(Protocol):
    def __call__(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        fock_a: NDArrayf64,
        fock_b: NDArrayf64,
    ) -> tuple[float, float]: ...


class XCGrad(Protocol):
    def __call__(self, density: NDArrayf64, grad: NDArrayf64) -> None: ...


class UXCGrad(Protocol):
    def __call__(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        grad: NDArrayf64,
    ) -> None: ...


@frozen
class _Unsupported:
    name: str

    def __call__(self, *args, **kwargs):
        raise NotImplementedError(
            f"{self.name} is not supported by this integral backend"
        )


@define(frozen=True, eq=False)
class Integrals:
    opts: IntOptions
    system: System
    bi: BasisInfo
    aux_bi: BasisInfo | None = None
    k_params: KParams = Factory(KParams)
    nn_repulsion: NNRepulsion = _Unsupported("nn_repulsion")
    nn_repulsion_grad: NNRepulsionGrad = _Unsupported("nn_repulsion_grad")
    build_hcore: BuildHCore = _Unsupported("build_hcore")
    onee_v: OneeV = _Unsupported("onee_v")
    hcore_grad: HCoreGrad = _Unsupported("hcore_grad")
    onee_v_grad: OneeVGrad = _Unsupported("onee_v_grad")
    compute_overlap: ComputeOverlap = _Unsupported("compute_overlap")
    overlap_grad: OverlapGrad = _Unsupported("overlap_grad")
    j_fock: JFock = _Unsupported("j_fock")
    j_grad: JGrad = _Unsupported("j_grad")
    k_fock: KFock = _Unsupported("k_fock")
    k_fock_mo: KFockMO | None = None
    k_grad: KGrad = _Unsupported("k_grad")
    k_grad_mo: KGradMO | None = None
    xc_fock: XCFock = _Unsupported("xc_fock")
    uxc_fock: UXCFock = _Unsupported("uxc_fock")
    xc_grad: XCGrad = _Unsupported("xc_grad")
    uxc_grad: UXCGrad = _Unsupported("uxc_grad")
    grid: GridIntegrator | None = None
    exact: "Integrals | None" = None


type IntWrapper = Integrals


class IntegralBase(Protocol):
    def __call__(
        self,
        system: System,
        basis: BasisSpecLike,
        opts: IntOptions | None = None,
    ) -> AbstractContextManager[Integrals]: ...


class IntegralLayer(Protocol):
    def __call__(self, intw: Integrals) -> AbstractContextManager[Integrals]: ...


class XCFunctional(Protocol):
    def __call__(
        self, intw: Integrals, *, polarized: bool
    ) -> AbstractContextManager[Integrals]: ...
