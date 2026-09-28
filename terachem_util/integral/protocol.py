from .grid.protocol import GridIntegrator
from ..system import System
from ..basis import BasisInfo
from ..typing import NDArrayf64

from attrs import define, field, Factory, evolve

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
    w_thre: float = thre_all_or(1e-11)
    thre_oe: float = thre_all_or(1e-12, scale=0.1)
    thre_j: float = thre_all_or(1e-11)
    thre_k: float = thre_all_or(1e-11)
    thre_xc: float = thre_all_or(1e-11)  # known as B_THRE in TeraChem
    thre_jk_grad: float = thre_all_or(1e-11)
    thre_spdp: float = 1e-5
    thre_mmecp: float = 1e-5
    omega: float | None = None
    grid_type: int = 1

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


class IntWrapper(Protocol):
    """Unified interface for integral backends."""

    @property
    def opts(self) -> IntOptions: ...
    @property
    def system(self) -> System: ...
    @property
    def bi(self) -> BasisInfo: ...
    @property
    def aux_bi(self) -> BasisInfo | None: ...
    @property
    def k_params(self) -> KParams: ...

    nn_repulsion: NNRepulsion
    nn_repulsion_grad: NNRepulsionGrad
    build_hcore: BuildHCore
    onee_v: OneeV
    hcore_grad: HCoreGrad
    onee_v_grad: OneeVGrad
    compute_overlap: ComputeOverlap
    overlap_grad: OverlapGrad
    j_fock: JFock
    j_grad: JGrad
    k_fock: KFock
    k_fock_mo: KFockMO | None
    k_grad: KGrad
    k_grad_mo: KGradMO | None
    xc_fock: XCFock
    uxc_fock: UXCFock
    xc_grad: XCGrad
    uxc_grad: UXCGrad
    grid: GridIntegrator | None


@define(slots=False)
class Integrals:
    opts: IntOptions
    system: System
    bi: BasisInfo
    aux_bi: BasisInfo | None = None
    k_params: KParams = field(factory=KParams, init=False)
    nn_repulsion: NNRepulsion = field(init=False)
    nn_repulsion_grad: NNRepulsionGrad = field(init=False)
    build_hcore: BuildHCore = field(init=False)
    onee_v: OneeV = field(init=False)
    hcore_grad: HCoreGrad = field(init=False)
    onee_v_grad: OneeVGrad = field(init=False)
    compute_overlap: ComputeOverlap = field(init=False)
    overlap_grad: OverlapGrad = field(init=False)
    j_fock: JFock = field(init=False)
    j_grad: JGrad = field(init=False)
    k_fock: KFock = field(init=False)
    k_fock_mo: KFockMO | None = field(default=None, init=False)
    k_grad: KGrad = field(init=False)
    k_grad_mo: KGradMO | None = field(default=None, init=False)
    xc_fock: XCFock = field(init=False)
    uxc_fock: UXCFock = field(init=False)
    xc_grad: XCGrad = field(init=False)
    uxc_grad: UXCGrad = field(init=False)
    grid: GridIntegrator | None = field(default=None, init=False)


class IntegralFactory(Protocol):
    def __call__(
        self,
        system: System,
        basis: str,
        opts: IntOptions | None = None,
    ) -> AbstractContextManager[Integrals]: ...


class IntegralContext(Protocol):
    def __call__(self, intw: Integrals) -> AbstractContextManager[Integrals]: ...


class XCFunctional(Protocol):
    def __call__(
        self, intw: Integrals, *, polarized: bool
    ) -> AbstractContextManager[Integrals]: ...
