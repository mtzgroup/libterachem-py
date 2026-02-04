from .diis_impl import DIIS as DIISImpl
from .protocol import SCFState
from ..util import Tabulator
from ..protocol import SCFMethod
from terachem_util.typing import FockLike, NDArrayf64

from attrs import define, field


@define
class DIIS[FockT: FockLike, DIISFockT: FockLike]:
    diis: DIISImpl[DIISFockT] = field(init=False)
    max_vec: int = 10
    conv_thre: float = 1.0e-6
    timing: bool = False

    def __attrs_post_init__(self):
        self.diis = DIISImpl(max_vec=self.max_vec)

    def _hook_scf_prerun(self, tab: Tabulator) -> None:
        tab.add_field(drms=("DIIS error", "{:13.10f}"), after="iter")
        if self.timing:
            tab.add_field(
                t_diis=("DIIS", "{:5.2f}"), t_diag=("Diag", "{:5.2f}"), after="t"
            )

    def reset(self) -> None:
        self.diis.reset()

    def step(
        self,
        method: SCFMethod[FockT, DIISFockT],
        fock: FockT,
        den: FockT,
        s: NDArrayf64,
        x: NDArrayf64,
        cycle: int,
        tab: Tabulator,
    ) -> SCFState[FockT]:
        with tab.add_timing("t_diis"):
            fock_d, error = method.prepare_diis(fock, den, s, x, cycle)
            self.diis.add_iteration(fock_d, error)
            drms = self.diis.get_latest_drms()
            fock_p = self.diis.extrapolate_fock()

        with tab.add_timing("t_diag"):
            den_p, eps, mo_coeff = method.fock2density(fock_p, x, cycle)

        tab.add_value(drms=drms)
        return SCFState(
            den=den_p,
            mo_energy=eps,
            mo_coeff=mo_coeff,
            converged=drms < self.conv_thre,
        )
