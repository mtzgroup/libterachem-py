from terachem_util.typing import NDArrayf64

from attrs import define, field
import numpy as np
import scipy.linalg

import logging
from typing import cast

logger = logging.getLogger(__name__)


@define
class BFGS:
    _x: NDArrayf64 | None = field(init=False, default=None)
    # x: rotation parameters at step i
    # y: H_diag * (grad[i+1] - grad[i])
    # grad_diff: grad[i+1] - grad[i]
    _history: list[tuple[NDArrayf64, NDArrayf64, NDArrayf64]] = field(
        init=False, factory=list
    )
    _grad_prev: NDArrayf64 | None = field(init=False, default=None)
    curv_tol: float = 1e-8

    def update(self, orb_grad: NDArrayf64, hess_diag: NDArrayf64) -> NDArrayf64:
        """Perform L-BFGS update to compute new rotation parameters."""
        if self._grad_prev is None:
            grad_diff = np.zeros_like(orb_grad)
        else:
            grad_diff = orb_grad - self._grad_prev
        self._grad_prev = orb_grad
        w = hess_diag * orb_grad
        y = hess_diag * grad_diff
        if self._x is None or not self._curv_test(self._x, grad_diff, y, self.curv_tol):
            # First iteration or bad curvature: simple Newton step
            self._history.clear()
            self._x = -w
            return self._x
        # L-BFGS two-loop recursion with history
        w, y = self._apply_history(self._history, w, y, orb_grad, grad_diff)
        w, y = self._apply_current_step(self._x, w, y, orb_grad, grad_diff)
        self._history.append((self._x, y, grad_diff))
        self._x = -w
        return self._x

    @staticmethod
    def _apply_history(
        history: list[tuple[NDArrayf64, NDArrayf64, NDArrayf64]],
        w: NDArrayf64,
        y: NDArrayf64,
        orb_grad: NDArrayf64,
        grad_diff: NDArrayf64,
    ) -> tuple[NDArrayf64, NDArrayf64]:
        """Apply L-BFGS history corrections to w and y."""
        for xi, yi, gdi in history:
            s1 = _safe_inv(xi @ gdi)
            s2 = _safe_inv(yi @ gdi)
            t_int = 1.0 + s1 / s2
            # Update w
            s3, s4 = xi @ orb_grad, yi @ orb_grad
            w += (t_int * s1 * s3 - s1 * s4) * xi - (s1 * s3) * yi
            # Update y
            s5, s6 = xi @ grad_diff, yi @ grad_diff
            y += (t_int * s1 * s5 - s1 * s6) * xi - (s1 * s5) * yi
        return w, y

    @staticmethod
    def _apply_current_step(
        x: NDArrayf64,
        w: NDArrayf64,
        y: NDArrayf64,
        orb_grad: NDArrayf64,
        grad_diff: NDArrayf64,
    ) -> tuple[NDArrayf64, NDArrayf64]:
        """Apply final L-BFGS update using current x and y."""
        s1 = _safe_inv(x @ grad_diff)
        s2 = _safe_inv(grad_diff @ y)
        t_int = 1.0 + s1 / s2
        s3, s4 = x @ orb_grad, y @ orb_grad
        w += (t_int * s1 * s3 - s1 * s4) * x - (s1 * s3) * y
        return w, y

    @staticmethod
    def _curv_test(
        s: NDArrayf64, y_raw: NDArrayf64, y: NDArrayf64, curv_tol: float
    ) -> bool:
        sTy = float(s @ y_raw)
        yTHy = float(y_raw @ y)
        s_norm, y_raw_norm = np.linalg.norm(s), np.linalg.norm(y_raw)
        sTy_tol = curv_tol * float(s_norm * y_raw_norm + 1e-30)
        yTHy_tol = curv_tol * float(y_raw_norm**2 + 1e-30)
        accept = (sTy > sTy_tol) and (yTHy > yTHy_tol)
        if not accept:
            logger.warning(
                f"BFGS acceptance test failed: "
                f"sTy={sTy:.2e} (thre={sTy_tol:.2e}), "
                f"yTHy={yTHy:.2e} (thre={yTHy_tol:.2e})"
            )
        return accept


def compute_grad(fock: NDArrayf64, c: NDArrayf64, nocc: int) -> NDArrayf64:
    f_vo = c[:, nocc:].T @ (fock @ c[:, :nocc])  # (nvir, nocc)
    return f_vo.ravel(order="F")


def compute_grad_rohf(
    fock: NDArrayf64, c: NDArrayf64, ndocc: int, nopen: int
) -> NDArrayf64:
    na, nb = ndocc + nopen, ndocc
    _, nmo = c.shape
    nvir_b = nmo - nb
    f_vo_a = c[:, na:].T @ (fock @ c[:, :na])  # (nvir_a, na)
    f_vo_b = c[:, nb:].T @ (fock @ c[:, :nb])  # (nvir_b, nb)
    grad_docc_virt = np.empty((nvir_b, nb))
    # docc-socc block: beta only
    grad_docc_virt[:nopen, :] = f_vo_b[:nopen, :]
    # docc-virt block: average of alpha and beta
    grad_docc_virt[nopen:, :] = 0.5 * (f_vo_a[:, :nb] + f_vo_b[nopen:, :])
    # socc-virt block: alpha only
    grad_socc_virt = f_vo_a[:, nb:na]  # (nvir_a, nopen)
    return np.concatenate(
        [grad_docc_virt.ravel(order="F"), grad_socc_virt.ravel(order="F")]
    )


def compute_hess(evals: NDArrayf64, nocc: int, n_start: int = 0) -> NDArrayf64:
    # approximate inverse Hessian: -1 / (eps_occ - eps_vir) for each (vir, occ) pair
    denom = evals[n_start:nocc][None, :] - evals[nocc:][:, None]  # (nvir, nocc)
    return (-_safe_inv(denom)).ravel(order="F")


def build_rotation_matrix(
    kappa: NDArrayf64, nocc: int, nmo: int, nopen: int | None = None
) -> NDArrayf64:
    """Construct and orthonormalize the rotation matrix."""
    # Build index pairs for docc-virt rotations (Fortran order: vir fast, occ slow)
    occ_idx = np.repeat(np.arange(nocc), nmo - nocc)
    vir_idx = np.tile(np.arange(nocc, nmo), nocc)

    # For ROHF: add socc-virt rotations
    if nopen is not None and nopen > 0:
        na = nocc + nopen
        occ_socc_idx = np.repeat(np.arange(nocc, na), nmo - na)
        vir_socc_idx = np.tile(np.arange(na, nmo), na - nocc)
        occ_idx = np.concatenate([occ_idx, occ_socc_idx])
        vir_idx = np.concatenate([vir_idx, vir_socc_idx])

    # U = exp(A) ≈ I + A, for small 𝜅
    u = np.eye(nmo)
    u[vir_idx, occ_idx] += kappa
    u[occ_idx, vir_idx] -= kappa
    return _orthonormalize(u)


def _orthonormalize(a: NDArrayf64) -> NDArrayf64:
    q, r = cast(tuple[NDArrayf64, NDArrayf64], scipy.linalg.qr(a, mode="economic"))
    q[:, (r.diagonal() < 0)] *= -1
    return q


def _safe_inv(val: NDArrayf64) -> NDArrayf64:
    """Compute 1/val with clamping for numerical stability."""
    eps = 1e-14
    denom = np.where(np.abs(val) >= eps, val, np.copysign(eps, val))
    return 1.0 / denom
