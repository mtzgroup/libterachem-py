from .diis_impl import MacroDIIS
from .orbital_step_impl import apply_orbital_step
from ..orbital_response import OrbitalStepBlocks
from .protocol import CASSCFConverger, CASSCFConvergerContext, ConvergerResult
from ..response.orbital_grad_impl import build_orbital_gradient
from ..orbitals import reorthogonalize_blockwise
from ..protocol import CASSCFRuntime
from ..integrals import CASSCFIntegrals
from ..ci.protocol import CIResult
from tc.scf.util import Tabulator

from attrs import define, field


@define
class TwoStep(CASSCFConverger):
    diis_max_vec: int = 10
    diis_start: int = 2
    hessian_floor: float = 1.0e-8
    conv_thre: float = 1.0e-6
    energy_conv_thre: float = 1.0e-10
    _diis: MacroDIIS = field(init=False)

    def __attrs_post_init__(self) -> None:
        self._diis = MacroDIIS(max_vec=self.diis_max_vec)

    def _hook_casscf_prerun(self, tab: Tabulator) -> None:
        tab.add_field(max_grad=("Max Grad", "{:13.10f}"), after="iter")

    def reset(self) -> None:
        self._diis.reset()

    def step(
        self,
        ctx: CASSCFConvergerContext,
        runtime: CASSCFRuntime,
        integrals: CASSCFIntegrals,
        ci_result: CIResult,
        delta_energy: float,
        cycle: int,
        tab: Tabulator,
    ) -> ConvergerResult:
        grad = build_orbital_gradient(
            ctx.intw,
            runtime.mo_coeff,
            integrals,
            ctx.mo,
            ci_result.opdm,
            ci_result.tpdm,
        )
        g = OrbitalStepBlocks(-grad.g.x, grad.g.layout)
        mo_next, _ = apply_orbital_step(
            runtime.mo_coeff, g, grad.b, ctx.mo, self.hessian_floor
        )
        self._diis.add_iteration(mo_next, grad.g_pq)
        if cycle >= self.diis_start:
            mo_next = self._diis.extrapolate()

        mo_next = reorthogonalize_blockwise(mo_next, ctx.overlap, ctx.mo)
        tab.add_value(max_grad=grad.max_orbital_gradient)
        return ConvergerResult(
            mo_coeff=mo_next,
            converged=(
                cycle > 1
                and abs(delta_energy) < self.energy_conv_thre
                and grad.max_orbital_gradient < self.conv_thre
            ),
        )
