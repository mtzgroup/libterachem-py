from pathlib import Path
from os import environ
from itertools import islice

from terachem import intbox
from attrs import define
import numpy as np
from numpy.typing import NDArray

NDArrayf64 = NDArray[np.float64]

BASIS_PATH = Path(environ["TeraChem"]) / "basis"

# Angular momentum mapping
MAX_ANGMOM = 5  # Maximum supported angular momentum
ANGL_INT_TO_LETTER = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g", 5: "h"}
ANGL_LETTER_TO_INT = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5}


def parse_atom(fh):
    basis = []
    while l := next(fh, "").strip():
        orb, n = l.split()
        bx = np.loadtxt(islice(fh, int(n)), dtype=float, unpack=True)  # alpha, coeff
        bx = np.copy(bx, order="C").reshape(2, -1)
        basis.append((ANGL_LETTER_TO_INT[orb.lower()], bx))
    return basis


def parse_basis_file(fh):
    all_basis = {}
    for l in fh:
        if l.startswith("ATOM"):
            all_basis[l.strip().split()[1]] = parse_atom(fh)
    return all_basis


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


@define
class BasisInfo:
    nao_cart: int
    nao_sph: int
    to_angmom_sph: NDArrayf64 = None
    to_atom_sph: NDArrayf64 = None
    to_angmom_cart: NDArrayf64 = None
    to_atom_cart: NDArrayf64 = None

    def get_reorder_indices_sph(self):
        """Get indices to convert from atom-major to angular momentum-major ordering for spherical basis."""
        return self.to_angmom_sph, self.to_atom_sph

    def get_reorder_indices_cart(self):
        """Get indices to convert from atom-major to angular momentum-major ordering for cartesian basis."""
        return self.to_angmom_cart, self.to_atom_cart

    def spherical_to_cartesian_order2(self, p: NDArrayf64) -> NDArrayf64:
        """
        Transform a order-2 tensor from spherical basis (atom-major)
        to cartesian basis (atom-major).
        """
        # Reorder to angular momentum-major
        p_angmom = p[self.to_angmom_sph, :][:, self.to_angmom_sph]

        # Convert to cartesian using intbox
        p_cart = np.zeros((self.nao_cart, self.nao_cart), dtype=np.float64)
        intbox.spherical_to_cartesian(p_angmom, p_cart)

        # Reorder back to atom-major for TeraChem
        p_atom = p_cart[self.to_atom_cart, :][:, self.to_atom_cart]

        return p_atom

    def cartesian_to_spherical_order2(self, p: NDArrayf64) -> NDArrayf64:
        """
        Transform a order-2 tensor from cartesian basis (atom-major)
        to spherical basis (atom-major).
        """
        # Reorder to angular momentum-major
        p_angmom = p[self.to_angmom_cart, :][:, self.to_angmom_cart]

        # Convert to spherical using intbox
        p_sph = np.zeros((self.nao_sph, self.nao_sph), dtype=np.float64)
        intbox.cartesian_to_spherical(p_angmom, p_sph)

        # Reorder back to atom-major for other programs
        p_atom = p_sph[self.to_atom_sph, :][:, self.to_atom_sph]

        return p_atom


def populate_basis_shells(basis_name: str, atm_names: list[str]) -> BasisInfo:
    """Prepare intbox with the given basis set and atoms."""
    with open(BASIS_PATH / basis_name, "r") as fh:
        basis = parse_basis_file(fh)

    nao_cart = 0
    nao_sph = 0

    # Use dictionaries to store ranges for each angular momentum
    ranges_sph = {angl: [] for angl in range(MAX_ANGMOM + 1)}
    ranges_cart = {angl: [] for angl in range(MAX_ANGMOM + 1)}

    for i, atm in enumerate(atm_names):
        shells = basis[atm]
        for angl, (alpha, coeff) in shells:
            coeff = normalize_shell(angl, alpha, coeff)
            intbox.init_shell(angl, i, len(alpha), alpha, coeff)
            snao_cart = (angl + 1) * (angl + 2) // 2  # Cartesian
            snao_sph = 2 * angl + 1  # Spherical

            if angl in ranges_sph:
                ranges_sph[angl].append(slice(nao_sph, nao_sph + snao_sph))
                ranges_cart[angl].append(slice(nao_cart, nao_cart + snao_cart))
            else:
                raise ValueError(
                    f"Unsupported angular momentum: {angl} ({ANGL_INT_TO_LETTER.get(angl, 'unknown')})"
                )

            nao_sph += snao_sph
            nao_cart += snao_cart

    # Compute reordering indices
    all_slices_sph = []
    all_slices_cart = []
    for angl in range(MAX_ANGMOM + 1):
        all_slices_sph.extend(ranges_sph[angl])
        all_slices_cart.extend(ranges_cart[angl])

    to_angmom_sph = []
    for s in all_slices_sph:
        to_angmom_sph.extend(range(s.start, s.stop))
    to_angmom_sph = np.array(to_angmom_sph)
    to_atom_sph = np.empty_like(to_angmom_sph)
    to_atom_sph[to_angmom_sph] = np.arange(len(to_angmom_sph))

    to_angmom_cart = []
    for s in all_slices_cart:
        to_angmom_cart.extend(range(s.start, s.stop))
    to_angmom_cart = np.array(to_angmom_cart)
    to_atom_cart = np.empty_like(to_angmom_cart)
    to_atom_cart[to_angmom_cart] = np.arange(len(to_angmom_cart))

    bi = BasisInfo(
        nao_cart=nao_cart,
        nao_sph=nao_sph,
        to_angmom_sph=to_angmom_sph,
        to_atom_sph=to_atom_sph,
        to_angmom_cart=to_angmom_cart,
        to_atom_cart=to_atom_cart,
    )
    return bi
