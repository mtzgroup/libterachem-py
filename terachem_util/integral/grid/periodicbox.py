from ..protocol import IntOptions
from ...typing import NDArrayf64

from attrs import define
import numpy as np


@define
class PeriodicGridIntegrator:
    opts: IntOptions

    @property
    def num_grids(self) -> int:
        from terachem_box import periodicbox

        return periodicbox.request_num_grids()

    def get_grid(self, point_xyz: NDArrayf64, w: NDArrayf64) -> None:
        from terachem_box import periodicbox

        periodicbox.get_grid(point_xyz, w)

    def reorder_points_pregradient(self) -> None:
        from terachem_box import periodicbox

        periodicbox.reorder_points_for_gradient_calculation()

    def integrate(self, f: NDArrayf64) -> float:
        from terachem_box import periodicbox

        return periodicbox.numerical_integration(f)

    def collocate_o0(self, density: NDArrayf64, rho: NDArrayf64) -> None:
        from terachem_box import periodicbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        gx, gy, gz = np.zeros_like(rho), np.zeros_like(rho), np.zeros_like(rho)
        periodicbox.density_on_grid_o1(thresp, thredp, density, rho, gx, gy, gz)

    def collocate_o1(
        self,
        density: NDArrayf64,
        rho: NDArrayf64,
        rhox: NDArrayf64,
        rhoy: NDArrayf64,
        rhoz: NDArrayf64,
    ) -> None:
        from terachem_box import periodicbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        periodicbox.density_on_grid_o1(thresp, thredp, density, rho, rhox, rhoy, rhoz)

    def collocate_o2(
        self,
        density: NDArrayf64,
        rho: NDArrayf64,
        rhox: NDArrayf64,
        rhoy: NDArrayf64,
        rhoz: NDArrayf64,
        rho_laplacian: NDArrayf64,
        rho_tau: NDArrayf64,
    ) -> None:
        raise NotImplementedError("collocate_o2 is not implemented for periodic box")

    def becke_grad(self, e: NDArrayf64, grad: NDArrayf64) -> None:
        from terachem_box import periodicbox

        periodicbox.becke_weights_gradient(e, grad)

    def vxc_fock_o0(self, v: NDArrayf64, fock: NDArrayf64) -> None:
        from terachem_box import periodicbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        vx, vy, vz = np.zeros_like(v), np.zeros_like(v), np.zeros_like(v)
        periodicbox.sum_xc_to_fock_o1(thresp, thredp, v, vx, vy, vz, fock)

    def vxc_fock_o1(
        self,
        v: NDArrayf64,
        vx: NDArrayf64,
        vy: NDArrayf64,
        vz: NDArrayf64,
        fock: NDArrayf64,
    ) -> None:
        from terachem_box import periodicbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        periodicbox.sum_xc_to_fock_o1(thresp, thredp, v, vx, vy, vz, fock)

    def vxc_fock_o2(
        self,
        v: NDArrayf64,
        vx: NDArrayf64,
        vy: NDArrayf64,
        vz: NDArrayf64,
        vlaplacian: NDArrayf64,
        vtau: NDArrayf64,
        fock: NDArrayf64,
    ) -> None:
        raise NotImplementedError("vxc_fock_o2 is not implemented for periodic box")

    def vxc_grad_o0(
        self,
        scale: float,
        density: NDArrayf64,
        v: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        from terachem_box import periodicbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        vx, vy, vz = np.zeros_like(v), np.zeros_like(v), np.zeros_like(v)
        periodicbox.sum_xc_to_gradient_o1(
            thresp, thredp, scale, density, v, vx, vy, vz, grad
        )

    def vxc_grad_o1(
        self,
        scale: float,
        density: NDArrayf64,
        v: NDArrayf64,
        vx: NDArrayf64,
        vy: NDArrayf64,
        vz: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        from terachem_box import periodicbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        periodicbox.sum_xc_to_gradient_o1(
            thresp, thredp, scale, density, v, vx, vy, vz, grad
        )

    def vxc_grad_o2(
        self,
        scale: float,
        density: NDArrayf64,
        v: NDArrayf64,
        vx: NDArrayf64,
        vy: NDArrayf64,
        vz: NDArrayf64,
        vlaplacian: NDArrayf64,
        vtau: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        raise NotImplementedError("vxc_grad_o2 is not implemented for periodic box")
