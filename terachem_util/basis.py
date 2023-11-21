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
    d_ranges: list[slice]

    def cartesian_to_spherical_rank2(self, p: NDArrayf64) -> NDArrayf64:
        if len(self.d_ranges) == 0:
            return p
        ps = np.copy(p)

        for r in self.d_ranges:
            ps[:, r] = ps[:, r] @ U_CATESIAN2SPHERICAL_D
            ps[r, :] = U_CATESIAN2SPHERICAL_D.T @ ps[r, :]

        # remove the extra s
        ind_rm = [r.stop - 1 for r in self.d_ranges]
        ps = np.delete(np.delete(ps, ind_rm, axis=0), ind_rm, axis=1)

        return ps

    def spherical_to_cartesian_rank2(self, p: NDArrayf64) -> NDArrayf64:
        if len(self.d_ranges) == 0:
            return p
        pc = p

        # add the extra s as zeros
        ind_add = [r.stop - 1 - i for i, r in enumerate(self.d_ranges)]
        pc = np.insert(np.insert(pc, ind_add, 0, axis=0), ind_add, 0, axis=1)

        for r in self.d_ranges:
            pc[:, r] = pc[:, r] @ U_CATESIAN2SPHERICAL_D.T
            pc[r, :] = U_CATESIAN2SPHERICAL_D @ pc[r, :]

        return pc


def populate_basis_shells(
    basis_name: str, atm_names: list[str]
) -> tuple[int, BasisInfo]:
    """Prepare intbox with the given basis set and atoms."""
    with open(BASIS_PATH / basis_name, "r") as fh:
        basis = parse_basis_file(fh)

    nao = 0
    d_ranges = []
    for i, atm in enumerate(atm_names):
        shells = basis[atm]
        for angl, (alpha, coeff) in shells:
            coeff = normalize_shell(angl, alpha, coeff)
            intbox.init_shell(angl, i, len(alpha), alpha, coeff)
            snao = (angl + 1) * (angl + 2) // 2  # Cartesian
            if angl == 2:  # D
                d_ranges.append(slice(nao, nao + snao))
            nao += snao
    return nao, BasisInfo(d_ranges)
