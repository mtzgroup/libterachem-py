from terachem_util.typing import NDArrayf64

from attrs import frozen

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .relaxed_density import RelaxedDensity
    from ..orbital_response import OrbitalStepBlocks
    from ..protocol import CASSCFResult, MOPartition
    from terachem_util.integral import IntWrapper


@frozen
class ResponseRHS:
    orbital: "OrbitalStepBlocks"
    ci: NDArrayf64


@frozen
class ActiveSpaceRDMs:
    opdm: NDArrayf64
    tpdm: NDArrayf64


@frozen
class CASSCFLagrangian:
    orbital_multiplier_matrix: NDArrayf64
    mo_matrix: NDArrayf64


class GradientTarget(Protocol):
    def evaluate(
        self,
        intw: "IntWrapper",
        hcore: NDArrayf64,
        mo: "MOPartition",
        result: "CASSCFResult",
    ) -> tuple["RelaxedDensity", "CASSCFLagrangian"]: ...


@frozen
class GradientContributions:
    nuclear: NDArrayf64
    core: NDArrayf64
    coulomb: NDArrayf64
    exchange: NDArrayf64
    overlap: NDArrayf64

    @property
    def total(self) -> NDArrayf64:
        return self.nuclear + self.core + self.coulomb + self.exchange + self.overlap
