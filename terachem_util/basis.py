from os import environ
from itertools import islice, chain
from functools import cache, cached_property
from collections.abc import Callable
from typing import Self, Protocol, TYPE_CHECKING

from attrs import define, field, frozen
import numpy as np

from .path import get_terachem_path
from .ecp import AtomECP, parse_ecp
from .typing import NDArrayf64, NDArrayInt

if TYPE_CHECKING:
    from .system import System


# Angular momentum mapping
ANGL_INT_TO_LETTER = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g", 5: "h", 6: "i"}
ANGL_LETTER_TO_INT = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6}
# AO basis: up to d by default; up to f when COMPILE_INCLUDE_F=1
MAX_ANGMOM_AO = 3 if environ.get("COMPILE_INCLUDE_F", "") else 2
# Aux basis: up to g by default; up to h when COMPILE_INCLUDE_F=1
MAX_ANGMOM_AUX = 5 if environ.get("COMPILE_INCLUDE_F", "") else 4

# TeraChem init.cpp Cartesian AO order within a shell, as (x, y, z) powers.
# fmt: off
CARTESIAN_POWERS = {
    0: [(0, 0, 0)],
    1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    2: [(1, 1, 0), (1, 0, 1), (0, 1, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2)],
    3: [
        (1, 1, 1),
        (2, 1, 0), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (0, 1, 2),
        (3, 0, 0), (0, 3, 0), (0, 0, 3),
    ],
}
# fmt: on


@define
class AtomBasis:
    shells: list[tuple[int, NDArrayf64]]
    ecp: AtomECP | None = None


def parse_shells(fh, *, max_angmom: int) -> list[tuple[int, NDArrayf64]]:
    shells = []
    while li := next(fh, "").strip():
        orb, n = li.split()
        bx = np.loadtxt(islice(fh, int(n)), dtype=float, unpack=True)  # alpha, coeff
        bx = np.copy(bx, order="C").reshape(2, -1)
        angl = ANGL_LETTER_TO_INT[orb.lower()]
        if angl > max_angmom:
            continue
        shells.append((angl, bx))
    return shells


def parse_basis_file(fh, *, max_angmom: int) -> dict[str, AtomBasis]:
    atoms: dict[str, AtomBasis] = {}
    atom = None
    for li in fh:
        if li.startswith("ATOM"):
            name = li.strip().split()[1]
            atom = atoms[name] = AtomBasis(parse_shells(fh, max_angmom=max_angmom))
        elif li.startswith("ECP") and "NCORE" in li:
            assert atom is not None
            atom.ecp = parse_ecp(li, fh)
    return atoms


@cache
def load_basis(basis_name: str, *, max_angmom: int) -> dict[str, AtomBasis]:
    with open(get_terachem_path() / "basis" / basis_name, "r") as fh:
        return parse_basis_file(fh, max_angmom=max_angmom)


type BasisSpecLike = BasisSpec | str | tuple[str, str]


@frozen
class BasisSpec:
    name: str
    aux: str | None = None

    @classmethod
    def of(cls, basis: BasisSpecLike) -> "BasisSpec":
        match basis:
            case BasisSpec():
                return basis
            case str():
                return cls(basis)
            case (name, aux):
                return cls(name, aux)
        raise TypeError(f"Invalid basis specification: {basis!r}")


def normalize_shell(angl, alpha, coeff):
    c1 = coeff * np.power(2 * alpha / np.pi, 0.75) * 2**angl * np.power(alpha, angl / 2)
    # fmt: off
    norm = (
        c1[:, None] @ c1[None, :]
        / np.power(alpha[:, None] + alpha[None, :], angl + 1.5)
    ).sum()
    # fmt: on
    norm *= 1 / 2**angl * np.power(np.pi, 1.5)
    norm = 1 / np.sqrt(norm)
    c1 *= norm
    return c1


class BasisConverter(Protocol):
    spherical_to_cartesian: Callable[[NDArrayf64, NDArrayf64], None]
    cartesian_to_spherical: Callable[[NDArrayf64, NDArrayf64], None]


type Shells = list[list[tuple[int, NDArrayf64, NDArrayf64]]]


@define
class BasisInfo:
    nao_cart: int
    nao_sph: int
    to_angmom_sph: NDArrayInt
    to_atom_sph: NDArrayInt
    to_angmom_cart: NDArrayInt
    to_atom_cart: NDArrayInt
    ranges_atom_cart: list[list[NDArrayInt]]
    """Ranges of AO indices, grouped by atom, then by shell.

    e.g.
    [
        [range_atom0_s0, range_atom0_s1, range_atom0_p0, ...],
        [range_atom1_s0, range_atom1_s1, range_atom1_p0, ...],
        ...,
    ]
    """
    shells_by_angmom: Shells
    """Shells from all atoms, grouped by angular momentum.

    e.g.
    [
        [(0, a_atom0_s0, c_atom0_s0), (0, a_atom0_s1, c_atom0_s1), (1, a_atom1_s0, c_atom1_s0), ...],
        [(0, a_atom0_p0, c_atom0_p0), (1, a_atom1_p0, c_atom1_p0), ...],
        ...,
    ]
    """
    ecp: list[AtomECP | None] = field(factory=list)
    """Effective core potential per atom, None where the element has no ECP in this basis."""

    @cached_property
    def core_electrons(self) -> NDArrayInt:
        """Core electrons replaced by the ECP, per atom; zeros without an ECP."""
        return np.array(
            [e.n_core if e is not None else 0 for e in self.ecp], dtype=np.intp
        )

    @property
    def has_ecp(self) -> bool:
        return any(e is not None for e in self.ecp)

    @property
    def n_core_electrons(self) -> int:
        return int(self.core_electrons.sum())

    def effective_charges(self, system: "System") -> NDArrayInt:
        """Nuclear charges seen by the valence electrons: Z minus ECP core."""
        return np.asarray(system.charges) - self.core_electrons

    def valence_spin(self, system: "System") -> tuple[int, int]:
        """(n_alpha, n_beta) valence electrons, accounting for any ECP core."""
        n = system.n_electrons - self.n_core_electrons
        return (n + system.multiplicity - 1) // 2, (n - system.multiplicity + 1) // 2

    def spherical_to_cartesian_order2(
        self, intbox: BasisConverter, p: NDArrayf64
    ) -> NDArrayf64:
        """
        Transform a order-2 tensor from spherical basis (atom-major)
        to cartesian basis (angular momentum-major).
        """
        # Reorder to angular momentum-major
        p_angmom = p[self.to_angmom_sph, :][:, self.to_angmom_sph]

        # Convert to cartesian using intbox
        p_cart = np.zeros((self.nao_cart, self.nao_cart), dtype=np.float64)
        intbox.spherical_to_cartesian(p_angmom, p_cart)

        return p_cart

    def cartesian_to_spherical_order2(
        self, intbox: BasisConverter, p: NDArrayf64
    ) -> NDArrayf64:
        """
        Transform a order-2 tensor from cartesian basis (angular momentum-major)
        to spherical basis (atom-major).
        """
        # Convert to spherical using intbox
        p_sph = np.zeros((self.nao_sph, self.nao_sph), dtype=np.float64)
        intbox.cartesian_to_spherical(p, p_sph)

        # Reorder back to atom-major for other programs
        p_atom = p_sph[self.to_atom_sph, :][:, self.to_atom_sph]

        return p_atom

    @classmethod
    def from_basis_file(
        cls, basis_name: str, atm_names: list[str], max_angmom: int = MAX_ANGMOM_AO
    ) -> Self:
        """Build BasisInfo for the given basis and atom list.
        Only shells with angl <= max_angmom are included.
        """
        basis = load_basis(basis_name, max_angmom=max_angmom)

        # Group shells by angular momentum (only shells with angl <= max_angmom)
        shells_by_angmom = [[] for _ in range(max_angmom + 1)]
        for i, atm in enumerate(atm_names):
            for angl, (alpha, coeff) in basis[atm].shells:
                coeff = normalize_shell(angl, alpha, coeff)
                shells_by_angmom[angl].append((i, alpha, coeff))

        # Ranges for each atoms
        ranges_sph = [[] for _ in range(len(atm_names))]
        ranges_cart = [[] for _ in range(len(atm_names))]

        nao_cart = 0
        nao_sph = 0
        for angl, shells in enumerate(shells_by_angmom):
            snao_cart = (angl + 1) * (angl + 2) // 2  # Cartesian
            snao_sph = 2 * angl + 1  # Spherical
            for i, alpha, coeff in shells:
                ranges_sph[i].append(np.arange(nao_sph, nao_sph + snao_sph))
                ranges_cart[i].append(np.arange(nao_cart, nao_cart + snao_cart))
                nao_sph += snao_sph
                nao_cart += snao_cart

        # Compute reordering indices
        def _slices_to_perm(ranges: list[list[NDArrayInt]]):
            to_atom = np.concatenate(list(chain.from_iterable(ranges)))
            to_angmom = np.empty_like(to_atom)
            to_angmom[to_atom] = np.arange(to_atom.size)
            return to_angmom, to_atom

        to_angmom_sph, to_atom_sph = _slices_to_perm(ranges_sph)
        to_angmom_cart, to_atom_cart = _slices_to_perm(ranges_cart)

        ecp = [basis[atm].ecp for atm in atm_names]

        bi = cls(
            nao_cart=nao_cart,
            nao_sph=nao_sph,
            to_angmom_sph=to_angmom_sph,
            to_atom_sph=to_atom_sph,
            to_angmom_cart=to_angmom_cart,
            to_atom_cart=to_atom_cart,
            ranges_atom_cart=ranges_cart,
            shells_by_angmom=shells_by_angmom,
            ecp=ecp,
        )
        return bi


class ShellInitializer(Protocol):
    def init_shell(
        self, angl: int, iatom: int, nprim: int, exps: NDArrayf64, coeffs: NDArrayf64, /
    ) -> None: ...


class AuxShellInitializer(Protocol):
    def init_shell_auxiliary(
        self, angl: int, iatom: int, nprim: int, exps: NDArrayf64, coeffs: NDArrayf64, /
    ) -> None: ...

    def set_spherical_auxiliary(self, spherical: bool, /) -> None: ...


def populate_basis_shells(
    box: ShellInitializer,
    basis_name: str,
    atm_names: list[str],
) -> BasisInfo:
    """Prepare box with the given AO basis and atoms (max angmom = MAX_ANGMOM_AO)."""
    bi = BasisInfo.from_basis_file(basis_name, atm_names, max_angmom=MAX_ANGMOM_AO)
    initialize_integral_shells(box, bi.shells_by_angmom)
    return bi


# NOTE: There isn't a `populate_auxbasis_shells` because aux basis requires startup and cleanup calls.
#       Consider using `.integral.use_integral` instead.


def initialize_integral_shells(
    box: ShellInitializer,
    shells_by_angmom: list[list[tuple[int, NDArrayf64, NDArrayf64]]],
):
    """Register AO shells with the box."""
    for angl, shells in enumerate(shells_by_angmom):
        for i, alpha, coeff in shells:
            box.init_shell(angl, i, len(alpha), alpha, coeff)


def initialize_auxbasis_shells(
    box: AuxShellInitializer,
    shells_by_angmom: list[list[tuple[int, NDArrayf64, NDArrayf64]]],
) -> None:
    """Register auxiliary (Cartesian) shells with the box."""
    box.set_spherical_auxiliary(False)
    for angl, shells in enumerate(shells_by_angmom):
        for i, alpha, coeff in shells:
            box.init_shell_auxiliary(angl, i, len(alpha), alpha, coeff)
