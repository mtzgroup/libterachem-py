from terachem_util.typing import NDArrayf64

from attrs import define, frozen

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from .ci.protocol import CIResult
    from .integrals import CASSCFIntegrals
    from tc.scf.session import SCFSession


class OrbitalGuessFn(Protocol):
    def __call__(
        self, scf_session: "SCFSession[Any, NDArrayf64]", /
    ) -> tuple[NDArrayf64, NDArrayf64]:
        """Return reference (mo_coeff, mo_energy)."""
        ...


@frozen
class ActiveSpace:
    """User-defined active space orbitals."""

    num_active_orbitals: int
    num_closed_orbitals: int
    active_orbitals: tuple[int, ...] | None = None
    "1-based indices"

    def __attrs_post_init__(self) -> None:
        if self.active_orbitals is None:
            return
        assert len(self.active_orbitals) == self.num_active_orbitals, (
            "active_orbitals length must match num_active_orbitals"
        )
        assert len(set(self.active_orbitals)) == len(self.active_orbitals), (
            "active_orbitals must not contain duplicates"
        )


@frozen
class MOPartition:
    """MO partition constants, for internal use only."""

    n_closed: int
    n_active: int
    nmo: int

    @property
    def n_virtual(self) -> int:
        return self.nmo - self.n_closed - self.n_active

    @property
    def space(self) -> tuple[slice, slice, slice]:
        """Slices for closed, active, and virtual orbitals"""
        return (
            slice(0, self.n_closed),
            slice(self.n_closed, self.n_closed + self.n_active),
            slice(self.n_closed + self.n_active, self.nmo),
        )


@define
class CASSCFRuntime:
    mo_coeff: NDArrayf64
    mo_energy: NDArrayf64


@define
class PreCASSCFData:
    hcore: NDArrayf64
    e_nuc: float
    overlap: NDArrayf64
    mo: MOPartition


@frozen
class CASSCFResult:
    energy: float
    runtime: CASSCFRuntime
    integrals: "CASSCFIntegrals"
    ci_result: "CIResult"
    converged: bool

    @property
    def mo_coeff(self) -> NDArrayf64:
        return self.runtime.mo_coeff

    @property
    def mo_energy(self) -> NDArrayf64:
        return self.runtime.mo_energy
