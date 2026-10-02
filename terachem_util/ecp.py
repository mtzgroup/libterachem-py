from .typing import NDArrayf64, NDArrayInt, NDArrayi32

import numpy as np
from attrs import define

import re
from itertools import islice
from collections.abc import Callable, Iterator
from typing import Protocol


# Mirrors ECP_ANGL_TYPES in TeraChem's intbox (ecp_basis.h).
ECP_ANGL_TYPES = 5


@define
class ECPBlock:
    """One radial channel of an atom's effective core potential.

    Term k is `coeffs[k] * r**(powers[k] - 2) * exp(-exps[k] * r**2)`.
    """

    is_local: bool
    angl: int
    powers: NDArrayInt
    exps: NDArrayf64
    coeffs: NDArrayf64


@define
class AtomECP:
    n_core: int
    max_l: int
    blocks: list[ECPBlock]


_HEADER = re.compile(r"NCORE=\s*(\d+).*?MAXL=\s*(\d+)")


def parse_ecp(header: str, fh: Iterator[str]) -> AtomECP:
    """Parse one atom's ECP given its `ECP NCORE= ... MAXL= ...` header line.

    The `X-UL` channel labels are positional, matching TeraChem: the first
    block is the local part (angular momentum MAXL), each subsequent block k
    is the projector for angular momentum k-1.
    """
    m = _HEADER.search(header)
    assert m is not None
    n_core, max_l = (int(g) for g in m.groups())
    blocks = []
    for k in range(max_l + 1):
        while not (li := next(fh)).strip():
            pass
        n_terms = int(li.split()[1])
        rows = np.loadtxt(islice(fh, n_terms), dtype=float, ndmin=2)
        blocks.append(
            ECPBlock(
                is_local=k == 0,
                angl=max_l if k == 0 else k - 1,
                powers=rows[:, 0].astype(np.intp),
                exps=rows[:, 1],
                coeffs=rows[:, 2],
            )
        )
    return AtomECP(n_core, max_l, blocks)


class ECPInitializer(Protocol):
    init_ecp: Callable[[bool, int, int, int, float, float], None]
    startup_ecp: Callable[[NDArrayi32, NDArrayi32], None]
    clear_ecp: Callable[[], None]


def initialize_ecp(box: ECPInitializer, present: list[tuple[int, AtomECP]]) -> None:
    box.clear_ecp()
    lshell = np.zeros(ECP_ANGL_TYPES, dtype=np.int32)
    shell = np.zeros(ECP_ANGL_TYPES, dtype=np.int32)
    for _, atom_ecp in present:
        for blk in atom_ecp.blocks:
            (lshell if blk.is_local else shell)[blk.angl] += len(blk.powers)
    box.startup_ecp(lshell, shell)
    for center, atom_ecp in present:
        for blk in atom_ecp.blocks:
            for power, exp, coeff in zip(blk.powers, blk.exps, blk.coeffs):
                # IntBox takes the bare radial exponent
                box.init_ecp(blk.is_local, blk.angl, center, int(power) - 2, exp, coeff)
