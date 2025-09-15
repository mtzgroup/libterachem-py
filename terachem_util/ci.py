from terachem.types.cibox import ActiveSpaceInfo, CIBoxOptions, DavidsonOptions
import numpy as np

from .context import cibox
from .typing import NDArrayf64

from contextlib import contextmanager
from typing import Generator, Protocol, Callable

__all__ = [
    "cibox",
    "ActiveSpaceInfo",
    "declare_cibox_options",
    "declare_davidson_options",
    "build_integrals",
]

ALL_SPIN_MULTIPLICITY = [
    "singlet",
    "doublet",
    "triplet",
    "quartet",
    "quintet",
    "sextet",
    "septet",
]


# Ref: cibox/src/parser.cpp


@contextmanager
def declare_cibox_options() -> Generator[CIBoxOptions, None, None]:
    opts = CIBoxOptions()
    opts.set_defaults()
    yield opts
    opts.target_states = np.array(
        [getattr(opts, f"num_{state}s") for state in ALL_SPIN_MULTIPLICITY]
    )
    opts.num_states = sum(
        getattr(opts, f"num_{state}s") + getattr(opts, f"num_core_{state}s")
        for state in ALL_SPIN_MULTIPLICITY
    )


@contextmanager
def declare_davidson_options(
    opts: CIBoxOptions,
) -> Generator[DavidsonOptions, None, None]:
    dav_opt = DavidsonOptions()
    dav_opt.set_defaults(opts.num_states)
    yield dav_opt
    dav_opt.sanity_check()
    opts.dav_opt = dav_opt


class JKBuilder(Protocol):
    j_fock_gen: Callable[
        [float, float, float, float, float, NDArrayf64, NDArrayf64], None
    ]
    k_fock_sym: Callable[
        [float, float, float, float, float, NDArrayf64, NDArrayf64], None
    ]


def build_integrals(
    intbox: JKBuilder,
    asp: ActiveSpaceInfo,
    C_mo: NDArrayf64,
    hcore: NDArrayf64,
    e_nuc: float,
    thresp: float = 0.0,
    thredp: float = 0.0,
) -> tuple[NDArrayf64, float, NDArrayf64]:
    n_closed, n_active = asp.num_closed_orbitals, asp.num_active_orbitals
    h_frz, e_core = compute_h_frz_and_e_core(
        intbox, C_mo, hcore, n_closed, thresp, thredp
    )
    e_core += e_nuc
    C_act = C_mo[:, n_closed : n_closed + n_active]
    v_tuvw = compute_v_tuvw(intbox, C_act, thresp, thredp)
    return h_frz, e_core, v_tuvw


def compute_h_frz_and_e_core(
    intbox: JKBuilder,
    C_mo: NDArrayf64,
    hcore_ao: NDArrayf64,
    num_closed: int,
    thresp: float = 0.0,
    thredp: float = 0.0,
    symmetrize: bool = True,
) -> tuple[NDArrayf64, float]:
    """
    Compute MO-space frozen-core one-electron operator (h_frz) and core energy (e_core).

    Mirrors the logic of activespace::build_OEIs for the parts we need:
      - Build spin-summed closed-shell AO density D = 2 * sum_i |i><i| over closed MOs
      - Accumulate two-electron contribution F_core(AO) = J(D) - 0.5 K(D)
      - Transform both Hcore(AO) and F_core(AO) to MO basis
      - Symmetrize and compute e_core = 2 * Tr[Hcore_MO(cc)] + Tr[F_core_MO(cc)]
      - Return h_frz = Hcore_MO + F_core_MO

    Args:
        C_mo: AO->MO coefficient matrix, shape (nao, nmo).
        hcore_ao: Core Hamiltonian in AO basis (T + V_ne), shape (nao, nao).
        num_closed: Number of closed (doubly occupied) orbitals.
        symmetrize: If True, enforce hermiticity by averaging with transpose.

    Returns:
        h_frz: MO-space frozen-core one-electron operator, shape (nmo, nmo).
        e_core: Scalar frozen-core energy (without extra corrections).
    """
    nao, nmo = C_mo.shape
    assert hcore_ao.shape == (nao, nao)
    assert 0 <= num_closed <= nmo

    # Spin-summed closed-shell AO density: D = 2 * C_closed C_closed^T
    C_closed = C_mo[:, :num_closed]
    D = (C_closed @ C_closed.T) * 2.0

    # Two-electron contribution from frozen core in AO basis: F_core = J(D) - 0.5 K(D)
    F_core_ao = np.zeros((nao, nao), dtype=np.float64)
    intbox.j_fock_gen(thresp, thredp, 1.0, 0.0, 0.0, D, F_core_ao)
    intbox.k_fock_sym(thresp, thredp, -0.5, 0.0, 0.0, D, F_core_ao)

    # Transform to MO basis: X_MO = C^T X_AO C
    CT = C_mo.T
    Hcore_mo = CT @ hcore_ao @ C_mo
    F_core_mo = CT @ F_core_ao @ C_mo

    if symmetrize:
        Hcore_mo = 0.5 * (Hcore_mo + Hcore_mo.T)
        F_core_mo = 0.5 * (F_core_mo + F_core_mo.T)

    # Core energy: e_core = 2 * sum_i Hcore_mo[ii] + sum_i F_core_mo[ii] over closed i
    i_closed = slice(0, num_closed)
    e_one = 2.0 * np.trace(Hcore_mo[i_closed, i_closed])
    e_two = np.trace(F_core_mo[i_closed, i_closed])
    e_core = float(e_one + e_two)

    # Frozen-core one-electron operator in MO basis
    h_frz = Hcore_mo + F_core_mo

    return np.ascontiguousarray(h_frz), e_core


def compute_v_tuvw(
    intbox: JKBuilder,
    C_active: NDArrayf64,
    thresp: float = 0.0,
    thredp: float = 0.0,
    symmetrize: bool = True,
) -> NDArrayf64:
    """
    Build MO-transformed two-electron Coulomb integrals v_tuvw for the active space.

    Mirrors the key steps of activespace::build_TEIs for the J part:
      1) For each active pair (t,u), form AO density D_mn = C_{mt} C_{nu}
      2) Build J matrix V_mn = J(D)
      3) Transform to active MO basis: v_tuvw = C^T V C
      4) Enforce (t<->u), (v<->w), and (tu)<->(vw) symmetries

    Args:
        C_active: AO->active-MO coefficients, shape (nao, n_act).
        symmetrize: If True, enforce tensor symmetries by averaging.

    Returns:
        v_tuvw: array of shape (n_act^2, n_act^2) in row-major order,
          where the mapping is [t,u,v,w] -> [t*n_act + u, v*n_act + w].
    """
    nao, n_act = C_active.shape

    v = np.zeros((n_act, n_act, n_act, n_act), dtype=np.float64)

    # Scratch buffers for AO density and Coulomb build
    D = np.zeros((nao, nao), dtype=np.float64)
    J = np.zeros((nao, nao), dtype=np.float64)

    # Precompute C^T
    CT = C_active.T.copy()

    # Loop over unique (t,u) with u<=t, mirror to (u,t)
    for t in range(n_act):
        ct = C_active[:, t]
        for u in range(t + 1):
            cu = C_active[:, u]

            # D = outer(C[:, t], C[:, u])
            # Zero and build J(D)
            np.multiply.outer(ct, cu, out=D)
            J.fill(0.0)
            intbox.j_fock_gen(thresp, thredp, 1.0, 0.0, 0.0, D, J)

            block = CT @ J @ C_active

            # Fill symmetric (t,u) and (u,t)
            v[t, u, :, :] = block
            if t != u:
                v[u, t, :, :] = block

    if symmetrize:
        # (v,w) symmetry within the last two indices
        v = 0.5 * (v + v.swapaxes(2, 3))
        # (t,u) symmetry within the first two indices
        v = 0.5 * (v + v.swapaxes(0, 1))
        # (tu) <-> (vw) pair-exchange symmetry
        v = 0.5 * (v + v.transpose(2, 3, 0, 1))

    return np.ascontiguousarray(v.reshape((n_act * n_act, n_act * n_act)))
