from tc.guess.sad_sa import spherical_average_sad_cart
from terachem_util.basis import CARTESIAN_POWERS

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from math import prod
from itertools import pairwise


@pytest.fixture(scope="session", autouse=True)
def gpu_context():
    yield  # skip GPUBox context


def test_average_matches_spatial_rotations():
    # Repeated, unordered shells exercise every same-l cross-shell pairing.
    angular_momenta = [3, 2, 1, 0, 3, 2]
    rng = np.random.default_rng(42)
    shells = cart_shells(angular_momenta)
    factors = rng.normal(size=(sum(map(len, shells)), 4))
    density = factors @ factors.T
    original = density.copy()

    averaged = spherical_average_sad_cart(density, shells)

    reference = rotational_average(density, angular_momenta, rng)
    np.testing.assert_allclose(averaged, reference, atol=2e-12, rtol=0)
    np.testing.assert_array_equal(density, original)


def cart_shells(angular_momenta):
    offsets = np.cumsum([0, *(len(CARTESIAN_POWERS[ell]) for ell in angular_momenta)])
    return [np.arange(a, b) for a, b in pairwise(offsets)]


def rotational_average(density, angular_momenta, rng):
    """Integrate over SO(3) by rotating Cartesian polynomials."""
    points = rng.normal(size=(30, 3))
    fits = {ell: np.linalg.pinv(monomials(points, ell)) for ell in set(angular_momenta)}
    average = np.zeros_like(density)
    # T D T.T has degree <= 2 * lmax in the Euler angles; these grids integrate it exactly.
    lmax = max(angular_momenta)
    angles = np.arange(2 * lmax + 1) * (2 * np.pi / (2 * lmax + 1))
    cos_beta, weights = np.polynomial.legendre.leggauss(lmax + 1)
    for alpha in angles:
        for gamma in angles:
            for cosine, weight in zip(cos_beta, weights):
                rotation = Rotation.from_euler("ZYZ", [alpha, np.arccos(cosine), gamma])
                rotated = rotation.apply(points)
                transform = block_diag(
                    *(fits[ell] @ monomials(rotated, ell) for ell in angular_momenta)
                )
                average += weight * (transform @ density @ transform.T)
    return average / (2 * len(angles) ** 2)


def monomials(points, ell):
    powers = np.array(CARTESIAN_POWERS[ell])
    norms = np.sqrt([prod(moment(2 * n) for n in p) for p in powers])
    return np.prod(points[:, None, :] ** powers[None, :, :], axis=2) / norms


def moment(n):
    """Moment of a unit-variance Gaussian."""
    return 0 if n % 2 else prod(range(1, n, 2))
