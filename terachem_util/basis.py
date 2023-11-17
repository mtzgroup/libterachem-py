from pathlib import Path
from os import environ
from itertools import islice

from terachem import intbox
import numpy as np

BASIS_PATH = Path(environ["TeraChem"]) / "basis"

ANGL = dict(S=0, P=1, D=2, F=3)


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


def populate_basis_shells(basis_name: str, atm_names: list[str]) -> int:
    """Prepare intbox with the given basis set and atoms."""
    with open(BASIS_PATH / basis_name) as fh:
        basis = parse_basis_file(fh)

    nao = 0
    for i, atm in enumerate(atm_names):
        shells = basis[atm]
        for angl, (alpha, coeff) in shells:
            coeff = normalize_shell(angl, alpha, coeff)
            intbox.init_shell(angl, i, len(alpha), alpha, coeff)
            nao += (angl + 1) * (angl + 2) // 2
    return nao
