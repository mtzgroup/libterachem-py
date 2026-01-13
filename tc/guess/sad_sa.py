from terachem_util.typing import NDArrayf64, NDArrayInt
from terachem_util.basis import BasisInfo

import numpy as np

# --- Constants copied from sad.cpp (cartesian ordering assumed) ---
# p: px, py, pz
# d (6): dxy, dxz, dyz, dxx, dyy, dzz
# f (10): fxyz, fxxy, fxyy, fxxz, fyyz, fxzz, fyzz, fxxx, fyyy, fzzz

_sqrt = np.sqrt

# fmt: off
S_CART_DD = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, 1, 1/3, 1/3],
    [0, 0, 0, 1/3, 1, 1/3],
    [0, 0, 0, 1/3, 1/3, 1],
], dtype=np.float64)

# (dxy, dxz, dyz, dx^2-y^2, dz^2, s-like)
U_CART_TO_SPH_D = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, _sqrt(3)/2, -0.5, 1/_sqrt(5)],
    [0, 0, 0, -_sqrt(3)/2, -0.5, 1/_sqrt(5)],
    [0, 0, 0, 0, 1, 1/_sqrt(5)],
], dtype=np.float64)
UT_CART_TO_SPH_D = U_CART_TO_SPH_D.T
SU_D = S_CART_DD @ U_CART_TO_SPH_D

S_CART_FF = np.array([
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 1/3, 0, 1/_sqrt(5), 0],
    [0, 0, 1, 0, 0, 1/3, 0, 1/_sqrt(5), 0, 0],
    [0, 0, 0, 1, 1/3, 0, 0, 0, 0, 1/_sqrt(5)],
    [0, 0, 0, 1/3, 1, 0, 0, 0, 0, 1/_sqrt(5)],
    [0, 0, 1/3, 0, 0, 1, 0, 1/_sqrt(5), 0, 0],
    [0, 1/3, 0, 0, 0, 0, 1, 0, 1/_sqrt(5), 0],
    [0, 0, 1/_sqrt(5), 0, 0, 1/_sqrt(5), 0, 1, 0, 0],
    [0, 1/_sqrt(5), 0, 0, 0, 0, 1/_sqrt(5), 0, 1, 0],
    [0, 0, 0, 1/_sqrt(5), 1/_sqrt(5), 0, 0, 0, 0, 1],
], dtype=np.float64)

# (7 f-like) + (px,py,pz)
U_CART_TO_SPH_F = np.array([
    # y(3x^2-y^2), xyz, yz^2, z^3, xz^2, z(x^2-y^2), x(x^2-3y^2), px, py, pz
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1.5/_sqrt(2), 0, -0.5 * _sqrt(0.3), 0, 0, 0, 0, 0, _sqrt(3/35), 0],
    [0, 0, 0, 0, -0.5 * _sqrt(0.3), 0, -1.5 / _sqrt(2), _sqrt(3/35), 0, 0],
    [0, 0, 0, -1.5 / _sqrt(5), 0, _sqrt(3/2), 0, 0, 0, _sqrt(3/35)],
    [0, 0, 0, -1.5 / _sqrt(5), 0, -_sqrt(3/2), 0, 0, 0, _sqrt(3/35)],
    [0, 0, 0, 0, 2 * _sqrt(0.3), 0, 0, _sqrt(3/35), 0, 0],
    [0, 0, 2 * _sqrt(0.3), 0, 0, 0, 0, 0, _sqrt(3/35), 0],
    [0, 0, 0, 0, -0.5*_sqrt(1.5), 0, 0.5*_sqrt(2.5), _sqrt(3/7), 0, 0],
    [-0.5 * _sqrt(2.5), 0, -0.5*_sqrt(1.5), 0, 0, 0, 0, 0, _sqrt(3/7), 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, _sqrt(3/7)],
], dtype=np.float64)
UT_CART_TO_SPH_F = U_CART_TO_SPH_F.T
SU_F = S_CART_FF @ U_CART_TO_SPH_F

S_CART_PF = np.array([
    # fxyz, fxxy, fxyy, fxxz, fyyz, fxzz, fyzz, fxxx, fyyy, fzzz
    [0, 0, 1/_sqrt(3), 0, 0, 1/_sqrt(3), 0, _sqrt(3/5), 0, 0],  # px
    [0, 1/_sqrt(3), 0, 0, 0, 0, 1/_sqrt(3), 0, _sqrt(3/5), 0],  # py
    [0, 0, 0, 1/_sqrt(3), 1/_sqrt(3), 0, 0, 0, 0, _sqrt(3/5)],  # pz
], dtype=np.float64)
# fmt: on

_SHELL_SIZE_TO_LETTER = {1: "s", 3: "p", 6: "d", 10: "f"}  # cart sizes: (l+1)(l+2)/2


def _shell_type(n: int) -> str:
    if (letter := _SHELL_SIZE_TO_LETTER.get(n)) is None:
        raise NotImplementedError(
            f"SAD spherical averaging not supported for cart shell size={n}"
        )
    return letter


def spherical_average_sad_cart(
    dm: NDArrayf64, bi: BasisInfo, atom_i: int = 0
) -> NDArrayf64:
    """Spherical averaging for SAD guess in cartesian AO basis for a single atom block.

    Unlike the conventional cartesian-to-spherical transformation,
    the conversion here preserves the extra subspace (e.g., the s-like component
    from 6 cartesian d functions, or the p-like component from 10 cartesian f functions).
    """
    if dm.shape[0] == bi.nao_sph and bi.nao_sph < bi.nao_cart:
        return dm  # Already in spherical AO dimension

    shells = list(bi.ranges_atom_cart[atom_i])
    shell_types = [_shell_type(len(r)) for r in shells]

    dm2 = np.copy(dm)
    for a, (idx_a, type_a) in enumerate(zip(shells, shell_types)):
        for b in range(a, len(shells)):
            idx_b, type_b = shells[b], shell_types[b]
            pair = (type_a, type_b)
            on_diagonal = a == b

            if pair == ("s", "s"):
                continue  # Already spherical

            if pair == ("p", "p"):
                sym = _symmetrize(dm2, idx_a, idx_b)
                mean = np.trace(sym) / 3.0
                _set_symmetric(dm2, idx_a, idx_b, np.eye(3) * mean)
                continue

            if pair == ("s", "d"):
                sym = _symmetrize(dm2, idx_a, idx_b)  # (1,6)
                mean = sym[0, 3:6].mean()  # average over dxx, dyy, dzz
                block = np.zeros((1, 6), dtype=np.float64)
                block[0, 3:6] = mean
                _set_symmetric(dm2, idx_a, idx_b, block)
                continue

            if pair == ("d", "d"):
                sym = _symmetrize(dm2, idx_a, idx_b)  # (6,6)
                # Transform to spherical: 5 d-orbitals + 1 s-like
                pop_sph = UT_CART_TO_SPH_D @ (sym @ S_CART_DD) @ U_CART_TO_SPH_D
                avg_d = np.trace(pop_sph[:5, :5]) / 5.0

                pop_sph_avg = np.zeros_like(pop_sph)
                pop_sph_avg[:5, :5] = np.eye(5) * avg_d
                pop_sph_avg[5, 5] = pop_sph[5, 5]  # preserve s-like component

                block = SU_D @ pop_sph_avg @ UT_CART_TO_SPH_D
                if on_diagonal:
                    block = _force_symmetric(block)
                _set_symmetric(dm2, idx_a, idx_b, block)
                continue

            if pair == ("p", "f"):
                sym = _symmetrize(dm2, idx_a, idx_b)  # (3,10)
                # Average over the 9 nonzero overlap coefficients
                spherical_sum = (S_CART_PF * sym).sum() / 9.0
                block = np.zeros((3, 10), dtype=np.float64)
                mask = S_CART_PF > 0
                block[mask] = spherical_sum / S_CART_PF[mask]
                _set_symmetric(dm2, idx_a, idx_b, block)
                continue

            if pair == ("f", "f"):
                sym = _symmetrize(dm2, idx_a, idx_b)  # (10,10)
                # Transform to spherical: 7 f-orbitals + 3 p-like
                pop_sph = UT_CART_TO_SPH_F @ (sym @ S_CART_FF) @ U_CART_TO_SPH_F
                avg_f = np.trace(pop_sph[:7, :7]) / 7.0
                avg_p = np.trace(pop_sph[7:, 7:]) / 3.0

                pop_sph_avg = np.zeros_like(pop_sph)
                pop_sph_avg[:7, :7] = np.eye(7) * avg_f
                pop_sph_avg[7:, 7:] = np.eye(3) * avg_p

                block = SU_F @ pop_sph_avg @ UT_CART_TO_SPH_F
                if on_diagonal:
                    block = _force_symmetric(block)
                _set_symmetric(dm2, idx_a, idx_b, block)
                continue

            # Mixed shell types without special handling -> zero
            _set_symmetric(dm2, idx_a, idx_b, np.zeros((len(idx_a), len(idx_b))))

    return dm2


def _symmetrize(dm: NDArrayf64, idx_a: NDArrayInt, idx_b: NDArrayInt) -> NDArrayf64:
    return 0.5 * (dm[np.ix_(idx_a, idx_b)] + dm[np.ix_(idx_b, idx_a)].T)


def _set_symmetric(
    dm: NDArrayf64, idx_a: NDArrayInt, idx_b: NDArrayInt, block: NDArrayf64
) -> None:
    dm[np.ix_(idx_a, idx_b)] = block
    dm[np.ix_(idx_b, idx_a)] = block.T


def _force_symmetric(x: NDArrayf64) -> NDArrayf64:
    # Symmetrize by copying lower triangle to upper triangle.
    return np.tril(x) + np.tril(x, -1).T
