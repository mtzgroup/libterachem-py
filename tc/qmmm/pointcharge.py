from ..scf.hook import Ref
from ..scf.protocol import SCFMethod
from terachem_util.integral import IntWrapper
from terachem_util.classical import nn_repulsion, nn_repulsion_grad
from terachem_util.units import Bohr
from terachem_util.typing import NDArrayf64, FockLike

from attrs import define, field
import numpy as np
import scipy

from pathlib import Path
from typing import Sequence, Self, Any, cast


@define(slots=False)
class PointCharge:
    geometry: NDArrayf64
    charges: list[float]
    self_interaction: bool = False
    "whether to include NN self-interaction of the point charges."
    _mmgrad: NDArrayf64 | None = field(init=False, default=None)

    def _hook_scf_preloop(
        self,
        intw: IntWrapper,
        e_nuc_ref: Ref[float],
        hcore: NDArrayf64,
        s: NDArrayf64,
        x: NDArrayf64,
    ) -> None:
        e_nuc_pc = self.fock(intw, hcore)
        e_nuc_ref.value += e_nuc_pc

    def _hook_gradient_postrun[FockT: FockLike](
        self,
        method: SCFMethod[FockT, Any],
        intw: IntWrapper,
        den: FockT,
        grad: NDArrayf64,
    ) -> None:
        d_total = den
        if not method.closed_shell:
            d_total = den[0] + den[1]
        grad_qm, grad_pc = self.grad(intw, cast(NDArrayf64, d_total))
        grad[...] += grad_qm
        self._mmgrad = grad_pc

    def mm_gradient(self) -> NDArrayf64:
        if self._mmgrad is None:
            raise ValueError("Run `.gradient()` from SCFSession first.")
        return self._mmgrad

    def fock(
        self,
        intw: IntWrapper,
        hcore: NDArrayf64,
    ) -> float:
        geom_qm, charges_qm = intw.system.geometry, intw.system.charges
        geom_pc, charges_pc = self.geometry, self.charges

        # nuclear-pointcharge
        e_nuc_pc = nn_repulsion_inter(geom_qm, geom_pc, charges_qm, charges_pc)
        if self.self_interaction:
            e_nuc_pc += nn_repulsion(geom_pc, charges_pc)

        # electron-pointcharge
        xyzq = np.c_[geom_pc, charges_pc]
        intw.onee_v(xyzq, hcore)

        return e_nuc_pc

    def grad(
        self,
        intw: IntWrapper,
        den: NDArrayf64,
    ) -> tuple[NDArrayf64, NDArrayf64]:
        geom_qm, charges_qm = intw.system.geometry, intw.system.charges
        geom_pc, charges_pc = self.geometry, self.charges

        # nuclear-pointcharge
        grad_qm, grad_pc = nn_repulsion_inter_grad(
            geom_qm, geom_pc, charges_qm, charges_pc
        )
        if self.self_interaction:
            nn_repulsion_grad(geom_pc, charges_pc, grad_pc)

        # electron-pointcharge
        xyzq = np.c_[geom_pc, charges_pc]
        intw.onee_v_grad(xyzq, den, grad_qm, grad_pc)

        return grad_qm, grad_pc

    @classmethod
    def from_str(cls, s: str, /, *, unit: str = "Angstrom") -> Self:
        cg = np.fromstring(s, sep=" ", dtype=np.float64).reshape((-1, 4))
        geom, charges = cg[:, 1:], cg[:, 0].tolist()
        if unit == "Angstrom":
            geom /= Bohr
        return cls(geometry=geom, charges=charges)

    @classmethod
    def from_xyzfile(cls, fname: Path | str, /, *, unit: str = "Angstrom") -> Self:
        s = Path(fname).read_text().split("\n", 2)[2]
        return cls.from_str(s, unit=unit)


def nn_repulsion_inter(
    coords_a: NDArrayf64,
    coords_b: NDArrayf64,
    charges_a: Sequence[float],
    charges_b: Sequence[float],
) -> float:
    dist = scipy.spatial.distance.cdist(coords_a, coords_b)
    charge_prod = np.outer(charges_a, charges_b)
    return float(np.sum(charge_prod / dist))


def nn_repulsion_inter_grad(
    coords_a: NDArrayf64,
    coords_b: NDArrayf64,
    charges_a: Sequence[float],
    charges_b: Sequence[float],
) -> tuple[NDArrayf64, NDArrayf64]:
    # coeff[i, j] = -q_a[i] * q_b[j] / |r_ij|^3
    dist = scipy.spatial.distance.cdist(coords_a, coords_b)
    coeff = -np.outer(charges_a, charges_b) / (dist**3)
    # grad[i,d] = Σ_j coeff[i,j] * (a[i,d] - b[j,d])
    #           = a[i,d] * Σ_j coeff[i,j] - (coeff @ b)[i,d]
    coeff_sum_a = coeff.sum(axis=1, keepdims=True)
    coeff_sum_b = coeff.sum(axis=0, keepdims=True).T
    grad_a = coords_a * coeff_sum_a - coeff @ coords_b
    grad_b = coords_b * coeff_sum_b - coeff.T @ coords_a
    return grad_a, grad_b
