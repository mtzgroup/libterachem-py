from ..protocol import IntOptions
from ...typing import NDArrayf64

from attrs import define


@define
class MolecularGridIntegrator:
    opts: IntOptions

    @property
    def num_grids(self) -> int:
        from terachem_box import gridbox

        return gridbox.request_num_grids()

    def get_grid(self, point_xyz: NDArrayf64, w: NDArrayf64) -> None:
        from terachem_box import gridbox

        gridbox.get_grid(point_xyz, w)

    def reorder_points_pregradient(self) -> None:
        from terachem_box import gridbox

        gridbox.reorder_points_for_gradient_calculation()

    def integrate(self, f: NDArrayf64) -> float:
        from terachem_box import gridbox

        return gridbox.numerical_integration(f)

    def collocate_o0(self, density: NDArrayf64, rho: NDArrayf64) -> None:
        from terachem_box import gridbox

        gridbox.collocation0(self.opts.thre_xc, self.opts.thre_spdp, density, rho)

    def collocate_o1(
        self,
        density: NDArrayf64,
        rho: NDArrayf64,
        rhox: NDArrayf64,
        rhoy: NDArrayf64,
        rhoz: NDArrayf64,
    ) -> None:
        from terachem_box import gridbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        gridbox.collocation1(thresp, thredp, density, rho, rhox, rhoy, rhoz)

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
        from terachem_box import gridbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        gridbox.collocation2(
            thresp, thredp, density, rho, rhox, rhoy, rhoz, rho_laplacian, rho_tau
        )

    def becke_grad(self, e: NDArrayf64, grad: NDArrayf64) -> None:
        from terachem_box import gridbox

        gridbox.becke_weights_gradient(e, grad)

    def vxc_fock_o0(self, v: NDArrayf64, fock: NDArrayf64) -> None:
        from terachem_box import gridbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        gridbox.potential0(thresp, thredp, v, fock)

    def vxc_fock_o1(
        self,
        v: NDArrayf64,
        vx: NDArrayf64,
        vy: NDArrayf64,
        vz: NDArrayf64,
        fock: NDArrayf64,
    ) -> None:
        from terachem_box import gridbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        gridbox.potential1(thresp, thredp, v, vx, vy, vz, fock)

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
        from terachem_box import gridbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        gridbox.potential2(thresp, thredp, v, vx, vy, vz, vlaplacian, vtau, fock)

    def vxc_grad_o0(
        self, scale: float, density: NDArrayf64, v: NDArrayf64, grad: NDArrayf64
    ) -> None:
        from terachem_box import gridbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        gridbox.potential_gradient0(thresp, thredp, scale, density, v, grad)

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
        from terachem_box import gridbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        gridbox.potential_gradient1(thresp, thredp, scale, density, v, vx, vy, vz, grad)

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
        from terachem_box import gridbox

        thresp, thredp = self.opts.thre_xc, self.opts.thre_spdp
        gridbox.potential_gradient2(
            thresp, thredp, scale, density, v, vx, vy, vz, vlaplacian, vtau, grad
        )
