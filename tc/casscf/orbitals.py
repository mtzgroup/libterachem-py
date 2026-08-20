from .protocol import ActiveSpace, MOPartition
from terachem_util.linalg import eigh_maybe_gpu
from terachem_util.typing import NDArrayf64, NDArrayInt

import numpy as np


def build_active_space_permutation(nmo: int, active_space: ActiveSpace) -> NDArrayInt:
    if active_space.active_orbitals is None:
        return np.arange(nmo, dtype=np.intp)

    active = tuple(x - 1 for x in active_space.active_orbitals)
    active_set = set(active)
    assert min(active) >= 0 and max(active) < nmo, (
        "active_orbitals index out of range for mo_coeff"
    )

    nc = active_space.num_closed_orbitals
    closed = [i for i in range(nmo) if i not in active_set][:nc]
    assert len(closed) == nc, "not enough non-active orbitals to fill closed block"

    used = set(closed) | active_set
    virtual = [i for i in range(nmo) if i not in used]
    perm = np.array([*closed, *active, *virtual], dtype=np.intp)
    assert len(perm) == nmo, "invalid active-space orbital permutation"
    return perm


def reorder_orbitals(
    mo_coeff: NDArrayf64, mo_energy: NDArrayf64, active_space: ActiveSpace
) -> tuple[NDArrayf64, NDArrayf64, NDArrayInt]:
    nmo = mo_coeff.shape[1]
    perm = build_active_space_permutation(nmo, active_space)
    return mo_coeff[:, perm], mo_energy[perm], perm


def reorthogonalize_blockwise(
    mo_coeff: NDArrayf64, overlap: NDArrayf64, mo: MOPartition
) -> NDArrayf64:
    n_closed, n_active, n_virtual = mo.n_closed, mo.n_active, mo.n_virtual
    assert n_virtual >= 0

    C = np.copy(mo_coeff)

    clsd, acti, virt = mo.space
    occ = slice(clsd.start, acti.stop)

    if n_closed > 0:
        C[:, clsd] = _reorthogonalize_block(C[:, clsd], overlap)

    if n_closed > 0 and n_active > 0:
        C[:, acti] = _project_out(C[:, acti], C[:, clsd], overlap)
    if n_active > 0:
        C[:, acti] = _reorthogonalize_block(C[:, acti], overlap)

    if n_virtual > 0:
        if n_closed + n_active > 0:
            C[:, virt] = _project_out(C[:, virt], C[:, occ], overlap)
        C[:, virt] = _reorthogonalize_block(C[:, virt], overlap)

    return C


def _project_out(block: NDArrayf64, ref: NDArrayf64, overlap: NDArrayf64) -> NDArrayf64:
    # block <- block - ref * (ref^T S block)
    return block - ref @ (ref.T @ overlap @ block)


def _reorthogonalize_block(block: NDArrayf64, overlap: NDArrayf64) -> NDArrayf64:
    ncol = block.shape[1]
    if ncol == 0:
        return block

    metric = block.T @ overlap @ block
    if ncol == 1:
        scale = float(np.sqrt(metric[0, 0]))
        assert scale > 0.0, "encountered non-positive metric during reorthogonalization"
        return block / scale

    eigval, eigvec = eigh_maybe_gpu(metric)
    assert np.min(eigval) > 0.0, (
        "encountered non-positive metric eigenvalue during reorthogonalization"
    )
    inv_sqrt = eigvec @ np.diag(eigval**-0.5) @ eigvec.T
    return block @ inv_sqrt
