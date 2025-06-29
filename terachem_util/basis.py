from pathlib import Path
from os import environ
from itertools import islice

from terachem import intbox
from attrs import define
import numpy as np
from numpy.typing import NDArray

NDArrayf64 = NDArray[np.float64]

BASIS_PATH = Path(environ["TeraChem"]) / "basis"

ANGL = dict(S=0, P=1, D=2, F=3)

# fmt: off
sqrt3_2 = np.sqrt(3.0) / 2.0
sqrt5_5 = 1.0 / np.sqrt(5.0)
U_CATESIAN2SPHERICAL_D = np.array([
#  xy, xz, yz,    x2-y2,  z^2,        s,
    1,  0,  0,        0,    0,        0,  # xy
    0,  1,  0,        0,    0,        0,  # xz
    0,  0,  1,        0,    0,        0,  # yz
    0,  0,  0,  sqrt3_2, -0.5,  sqrt5_5,  # xx
    0,  0,  0, -sqrt3_2, -0.5,  sqrt5_5,  # yy
    0,  0,  0,        0,    1,  sqrt5_5,  # zz
]).reshape(6, 6)
SPHERICAL_CANNONICAL_D = [0, 2, 4, 1, 3, 5]  # xy, yz, z^2, xz, x^2-y^2, s
U_CATESIAN2SPHERICAL_D = U_CATESIAN2SPHERICAL_D[:, SPHERICAL_CANNONICAL_D]
# fmt: on


def parse_atom(fh):
    basis = []
    while l := next(fh, "").strip():
        orb, n = l.split()
        bx = np.loadtxt(islice(fh, int(n)), dtype=float, unpack=True)  # alpha, coeff
        bx = np.copy(bx, order="C").reshape(2, -1)
        basis.append((ANGL[orb], bx))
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
    s_ranges_sph: list[slice]
    p_ranges_sph: list[slice]
    d_ranges_sph: list[slice]
    f_ranges_sph: list[slice]
    g_ranges_sph: list[slice]
    h_ranges_sph: list[slice]
    s_ranges_cart: list[slice]
    p_ranges_cart: list[slice]
    d_ranges_cart: list[slice]
    f_ranges_cart: list[slice]
    g_ranges_cart: list[slice]
    h_ranges_cart: list[slice]
    nao_cart: int
    nao_sph: int
    _to_angmom_sph: NDArrayf64 = None
    _to_atom_sph: NDArrayf64 = None
    _to_angmom_cart: NDArrayf64 = None
    _to_atom_cart: NDArrayf64 = None

    def __post_init__(self):
        """Compute and cache reordering indices after initialization."""
        # Cache spherical reordering indices
        all_slices_sph = (
            self.s_ranges_sph
            + self.p_ranges_sph
            + self.d_ranges_sph
            + self.f_ranges_sph
            + self.g_ranges_sph
            + self.h_ranges_sph
        )
        to_angmom_sph = []
        for s in all_slices_sph:
            to_angmom_sph.extend(range(s.start, s.stop))
        to_angmom_sph = np.array(to_angmom_sph)
        to_atom_sph = np.empty_like(to_angmom_sph)
        to_atom_sph[to_angmom_sph] = np.arange(len(to_angmom_sph))

        self._to_angmom_sph = to_angmom_sph
        self._to_atom_sph = to_atom_sph

        # Cache cartesian reordering indices
        all_slices_cart = (
            self.s_ranges_cart
            + self.p_ranges_cart
            + self.d_ranges_cart
            + self.f_ranges_cart
            + self.g_ranges_cart
            + self.h_ranges_cart
        )
        to_angmom_cart = []
        for s in all_slices_cart:
            to_angmom_cart.extend(range(s.start, s.stop))
        to_angmom_cart = np.array(to_angmom_cart)
        to_atom_cart = np.empty_like(to_angmom_cart)
        to_atom_cart[to_angmom_cart] = np.arange(len(to_angmom_cart))

        self._to_angmom_cart = to_angmom_cart
        self._to_atom_cart = to_atom_cart

    def get_reorder_indices_sph(self):
        """Get indices to convert from atom-major to angular momentum-major ordering for spherical basis."""
        return self._to_angmom_sph, self._to_atom_sph

    def get_reorder_indices_cart(self):
        """Get indices to convert from atom-major to angular momentum-major ordering for cartesian basis."""
        return self._to_angmom_cart, self._to_atom_cart

    def cartesian_to_spherical_rank2(self, p: NDArrayf64) -> NDArrayf64:
        """
        Transform a rank-2 tensor from cartesian basis (atom-major)
        to spherical basis (atom-major).
        Supports up to and including d-functions.
        """
        if len(self.d_ranges_cart) == 0:
            return p
        ps = np.copy(p)

        for r in self.d_ranges_cart:
            ps[:, r] = ps[:, r] @ U_CATESIAN2SPHERICAL_D
            ps[r, :] = U_CATESIAN2SPHERICAL_D.T @ ps[r, :]

        # remove the extra s
        ind_rm = [r.stop - 1 for r in self.d_ranges_cart]
        ps = np.delete(np.delete(ps, ind_rm, axis=0), ind_rm, axis=1)

        return ps

    def spherical_to_cartesian_rank2(self, p: NDArrayf64) -> NDArrayf64:
        """
        Transform a rank-2 tensor from spherical basis (atom-major)
        to cartesian basis (atom-major).
        Supports up to and including d-functions.
        """
        if len(self.d_ranges_cart) == 0:
            return p
        pc = p

        # add the extra s as zeros
        ind_add = [r.stop - 1 - i for i, r in enumerate(self.d_ranges_cart)]
        pc = np.insert(np.insert(pc, ind_add, 0, axis=0), ind_add, 0, axis=1)

        for r in self.d_ranges_cart:
            print(f"spherical_to_cartesian_rank2 r {r}")
            pc[:, r] = pc[:, r] @ U_CATESIAN2SPHERICAL_D.T
            pc[r, :] = U_CATESIAN2SPHERICAL_D @ pc[r, :]

        return pc

    def pyscf_to_terachem_rank2(self, p: NDArrayf64) -> NDArrayf64:
        """
        Transform a rank-2 tensor from PySCF spherical basis (atom-major)
        to TeraChem cartesian basis (angular momentum-major).
        """
        # Reorder to angular momentum-major
        p_angmom = p[self._to_angmom_sph, :][:, self._to_angmom_sph]

        # Convert to cartesian using intbox
        p_cart = np.zeros((self.nao_cart, self.nao_cart), dtype=np.float64)
        intbox.spherical_to_cartesian(p_angmom, p_cart)

        # Reorder back to atom-major for TeraChem
        p_terachem = p_cart[self._to_atom_cart, :][:, self._to_atom_cart]

        return p_terachem

    def terachem_to_pyscf_rank2(self, p: NDArrayf64) -> NDArrayf64:
        """
        Transform a rank-2 tensor from TeraChem cartesian basis (angular momentum-major)
        to PySCF spherical basis (atom-major).
        """
        # Reorder to angular momentum-major
        p_angmom = p[self._to_angmom_cart, :][:, self._to_angmom_cart]

        # Convert to spherical using intbox
        p_sph = np.zeros((self.nao_sph, self.nao_sph), dtype=np.float64)
        intbox.cartesian_to_spherical(p_angmom, p_sph)

        # Reorder back to atom-major for PySCF
        p_pyscf = p_sph[self._to_atom_sph, :][:, self._to_atom_sph]

        return p_pyscf


def populate_basis_shells(
    basis_name: str, atm_names: list[str]
) -> tuple[int, BasisInfo]:
    """Prepare intbox with the given basis set and atoms."""
    with open(BASIS_PATH / basis_name, "r") as fh:
        basis = parse_basis_file(fh)

    nao_cart = 0
    nao_sph = 0
    s_ranges_sph = []
    p_ranges_sph = []
    d_ranges_sph = []
    f_ranges_sph = []
    g_ranges_sph = []
    h_ranges_sph = []
    s_ranges_cart = []
    p_ranges_cart = []
    d_ranges_cart = []
    f_ranges_cart = []
    g_ranges_cart = []
    h_ranges_cart = []

    for i, atm in enumerate(atm_names):
        shells = basis[atm]
        for angl, (alpha, coeff) in shells:
            coeff = normalize_shell(angl, alpha, coeff)
            intbox.init_shell(angl, i, len(alpha), alpha, coeff)
            snao_cart = (angl + 1) * (angl + 2) // 2  # Cartesian
            snao_sph = 2 * angl + 1  # Spherical
            if angl == 0:  # S
                s_ranges_sph.append(slice(nao_sph, nao_sph + snao_sph))
                s_ranges_cart.append(slice(nao_cart, nao_cart + snao_cart))
            elif angl == 1:  # P
                p_ranges_sph.append(slice(nao_sph, nao_sph + snao_sph))
                p_ranges_cart.append(slice(nao_cart, nao_cart + snao_cart))
            elif angl == 2:  # D
                d_ranges_sph.append(slice(nao_sph, nao_sph + snao_sph))
                d_ranges_cart.append(slice(nao_cart, nao_cart + snao_cart))
            elif angl == 3:  # F
                f_ranges_sph.append(slice(nao_sph, nao_sph + snao_sph))
                f_ranges_cart.append(slice(nao_cart, nao_cart + snao_cart))
            else:
                raise ValueError(f"Unsupported angular momentum: {angl}")
            nao_sph += snao_sph
            nao_cart += snao_cart
    bi = BasisInfo(
        s_ranges_sph,
        p_ranges_sph,
        d_ranges_sph,
        f_ranges_sph,
        g_ranges_sph,
        h_ranges_sph,
        s_ranges_cart,
        p_ranges_cart,
        d_ranges_cart,
        f_ranges_cart,
        g_ranges_cart,
        h_ranges_cart,
        nao_cart,
        nao_sph,
    )
    bi.__post_init__()
    return bi
