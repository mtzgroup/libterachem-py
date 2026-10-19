from terachem_util.typing import NDArrayf64, NDArrayInt

import numpy as np

# Normalized Cartesian overlap metrics and spherical expansion coefficients.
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
U_SPH_TO_CART_D = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, _sqrt(3)/2, -0.5, 1/_sqrt(5)],
    [0, 0, 0, -_sqrt(3)/2, -0.5, 1/_sqrt(5)],
    [0, 0, 0, 0, 1, 1/_sqrt(5)],
], dtype=np.float64)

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
U_SPH_TO_CART_F = np.array([
    # y(3x^2-y^2), xyz, yz^2, z^3, xz^2, z(x^2-y^2), x(x^2-3y^2), px, py, pz
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1.5/_sqrt(2), 0, -0.5 * _sqrt(0.3), 0, 0, 0, 0, 0, _sqrt(3/35), 0],
    [0, 0, 0, 0, -0.5 * _sqrt(0.3), 0, -1.5 / _sqrt(2), _sqrt(3/35), 0, 0],
    [0, 0, 0, -1.5 / _sqrt(5), 0, _sqrt(3)/2, 0, 0, 0, _sqrt(3/35)],
    [0, 0, 0, -1.5 / _sqrt(5), 0, -_sqrt(3)/2, 0, 0, 0, _sqrt(3/35)],
    [0, 0, 0, 0, 2 * _sqrt(0.3), 0, 0, _sqrt(3/35), 0, 0],
    [0, 0, 2 * _sqrt(0.3), 0, 0, 0, 0, 0, _sqrt(3/35), 0],
    [0, 0, 0, 0, -0.5*_sqrt(1.5), 0, 0.5*_sqrt(2.5), _sqrt(3/7), 0, 0],
    [-0.5 * _sqrt(2.5), 0, -0.5*_sqrt(1.5), 0, 0, 0, 0, 0, _sqrt(3/7), 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, _sqrt(3/7)],
], dtype=np.float64)
# fmt: on

# { Cartesian shell size: (S, {l: U_l}) }.
# U_l's columns are orthonormal under S.
_SHELL_COMPONENTS = {
    # 1 s
    1: (np.eye(1), {0: np.eye(1)}),
    # 3 p
    3: (np.eye(3), {1: np.eye(3)}),
    # d: 5 d + 1 s
    6: (S_CART_DD, {2: U_SPH_TO_CART_D[:, :5], 0: U_SPH_TO_CART_D[:, 5:]}),
    # f: 7 f + 3 p
    10: (S_CART_FF, {3: U_SPH_TO_CART_F[:, :7], 1: U_SPH_TO_CART_F[:, 7:]}),
}


def spherical_average_sad_cart(dm: NDArrayf64, shells: list[NDArrayInt]) -> NDArrayf64:
    """Average an atom's Cartesian density over spatial rotations.

    `shells` are the atom's Cartesian AO index ranges, e.g. `bi.ranges_atom_cart[0]`.
    Preserve the lower angular-momentum components of Cartesian shells:
    the s component of d shells and the p components of f shells.
    """
    nao = sum(len(indices) for indices in shells)
    if dm.shape != (nao, nao):
        raise ValueError(f"expected Cartesian density of size {nao}, got {dm.shape}")

    for indices in shells:
        if len(indices) not in _SHELL_COMPONENTS:
            raise NotImplementedError(
                f"SAD spherical averaging not supported for cart shell size={len(indices)}"
            )

    averaged = np.copy(dm)
    for a, idx_a in enumerate(shells):
        sa, components_a = _SHELL_COMPONENTS[len(idx_a)]
        for idx_b in shells[a:]:
            sb, components_b = _SHELL_COMPONENTS[len(idx_b)]
            block = 0.5 * (dm[np.ix_(idx_a, idx_b)] + dm[np.ix_(idx_b, idx_a)].T)
            result = np.zeros_like(block)
            for ell in components_a.keys() & components_b.keys():
                ua, ub = components_a[ell], components_b[ell]
                # D_sph = U_a.T S_a D_cart S_b U_b; D_cart = U_a D_sph U_b.T.
                population = np.trace(ua.T @ sa @ block @ sb @ ub)
                result += (population / (2 * ell + 1)) * (ua @ ub.T)
            averaged[np.ix_(idx_a, idx_b)] = result
            averaged[np.ix_(idx_b, idx_a)] = result.T
    return averaged
