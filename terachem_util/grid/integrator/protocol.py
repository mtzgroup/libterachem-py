from ...typing import NDArrayf64

from typing import Protocol


class GridIntegrator(Protocol):
    @property
    def num_grids(self) -> int: ...

    def get_grid(self, point_xyz: NDArrayf64, w: NDArrayf64) -> None: ...

    def reorder_points_pregradient(self) -> None: ...

    def integrate(self, f: NDArrayf64) -> float: ...

    def collocate_o0(self, density: NDArrayf64, rho: NDArrayf64) -> None: ...

    def collocate_o1(
        self,
        density: NDArrayf64,
        rho: NDArrayf64,
        rhox: NDArrayf64,
        rhoy: NDArrayf64,
        rhoz: NDArrayf64,
    ) -> None: ...

    def collocate_o2(
        self,
        density: NDArrayf64,
        rho: NDArrayf64,
        rhox: NDArrayf64,
        rhoy: NDArrayf64,
        rhoz: NDArrayf64,
        rho_laplacian: NDArrayf64,
        rho_tau: NDArrayf64,
    ) -> None: ...

    def becke_grad(self, e: NDArrayf64, grad: NDArrayf64) -> None: ...

    def vxc_fock_o0(self, v: NDArrayf64, fock: NDArrayf64) -> None: ...

    def vxc_fock_o1(
        self,
        v: NDArrayf64,
        vx: NDArrayf64,
        vy: NDArrayf64,
        vz: NDArrayf64,
        fock: NDArrayf64,
    ) -> None: ...

    def vxc_fock_o2(
        self,
        v: NDArrayf64,
        vx: NDArrayf64,
        vy: NDArrayf64,
        vz: NDArrayf64,
        vlaplacian: NDArrayf64,
        vtau: NDArrayf64,
        fock: NDArrayf64,
    ) -> None: ...

    def vxc_grad_o0(
        self,
        scale: float,
        density: NDArrayf64,
        v: NDArrayf64,
        grad: NDArrayf64,
    ) -> None: ...

    def vxc_grad_o1(
        self,
        scale: float,
        density: NDArrayf64,
        v: NDArrayf64,
        vx: NDArrayf64,
        vy: NDArrayf64,
        vz: NDArrayf64,
        grad: NDArrayf64,
    ) -> None: ...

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
    ) -> None: ...
