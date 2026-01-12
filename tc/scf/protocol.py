from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64, FockLike

from typing import Protocol, ClassVar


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
