from pathlib import Path
from os import environ
from itertools import islice, chain

from terachem import intbox
from attrs import define
import numpy as np
from numpy.typing import NDArray

NDArrayf64 = NDArray[np.float64]
NDArrayInt = NDArray[np.intp]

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
    to_angmom_sph: NDArrayInt
    to_atom_sph: NDArrayInt
    to_angmom_cart: NDArrayInt
    to_atom_cart: NDArrayInt
    shells: list[list[tuple[NDArrayf64, NDArrayf64]]]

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


def populate_basis_shells(
    basis_name: str, atm_names: list[str], periodic: bool = False
) -> BasisInfo:
    """Prepare intbox with the given basis set and atoms."""
    if periodic:
        from terachem import periodicbox

        init_shell = periodicbox.init_shell
    else:
        init_shell = intbox.init_shell

    with open(BASIS_PATH / basis_name, "r") as fh:
        basis = parse_basis_file(fh)

    nao_cart = 0
    nao_sph = 0

    # Ranges for each angular momentum
    ranges_sph = [[] for _ in range(MAX_ANGMOM + 1)]
    ranges_cart = [[] for _ in range(MAX_ANGMOM + 1)]

    bi_shells: list[list[tuple[NDArrayf64, NDArrayf64]]] = []
    for i, atm in enumerate(atm_names):
        bi_shells.append([])
        shells = basis[atm]
        for angl, (alpha, coeff) in shells:
            coeff = normalize_shell(angl, alpha, coeff)
            init_shell(angl, i, len(alpha), alpha, coeff)
            bi_shells[-1].append((alpha, coeff))
            snao_cart = (angl + 1) * (angl + 2) // 2  # Cartesian
            snao_sph = 2 * angl + 1  # Spherical

            if angl > MAX_ANGMOM:
                raise ValueError(
                    f"Unsupported angular momentum: {angl} ({ANGL_INT_TO_LETTER.get(angl, 'unknown')})"
                )
            ranges_sph[angl].append(slice(nao_sph, nao_sph + snao_sph))
            ranges_cart[angl].append(slice(nao_cart, nao_cart + snao_cart))

            nao_sph += snao_sph
            nao_cart += snao_cart

    # Compute reordering indices
    def _slices_to_perm(ranges: list[list[slice]]):
        all_slices = chain.from_iterable(ranges)
        to_angmom = np.concatenate(
            [np.arange(s.start, s.stop, dtype=np.intp) for s in all_slices]
        )
        to_atom = np.empty_like(to_angmom)
        to_atom[to_angmom] = np.arange(to_angmom.size, dtype=np.intp)
        return to_angmom, to_atom

    to_angmom_sph, to_atom_sph = _slices_to_perm(ranges_sph)
    to_angmom_cart, to_atom_cart = _slices_to_perm(ranges_cart)

    bi = BasisInfo(
        nao_cart=nao_cart,
        nao_sph=nao_sph,
        to_angmom_sph=to_angmom_sph,
        to_atom_sph=to_atom_sph,
        to_angmom_cart=to_angmom_cart,
        to_atom_cart=to_atom_cart,
        shells=bi_shells,
    )
    return bi
