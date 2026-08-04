from .ah_orbital_impl import (
    AHOrbitalWorkspace,
    AHEigenOptions,
    orbital_only_augmented_hessian_step,
)
from .orbital_step_impl import apply_orbital_step_blocks
from .protocol import CASSCFConverger, CASSCFConvergerContext, ConvergerResult
from ..ci.protocol import CIResult
from ..integrals import CASSCFIntegrals
from ..orbitals import reorthogonalize_blockwise
from ..protocol import CASSCFRuntime
from tc.scf.util import Tabulator

from attrs import define, field, Factory


@define
class AugmentedHessian(CASSCFConverger):
    orbonly: bool = True
    reorth_interval: int = 20
    conv_thre: float = 1.0e-6
    energy_conv_thre: float = 1.0e-10
    eigen_opts: AHEigenOptions = Factory(
        lambda self: AHEigenOptions(eig_tol=self.conv_thre), takes_self=True
    )
    timing: bool = False
    _workspace: AHOrbitalWorkspace | None = field(init=False, default=None)

    def __attrs_post_init__(self) -> None:
        assert self.orbonly, "AugmentedHessian only supports orbonly=True"

    def _hook_casscf_prerun(self, tab: Tabulator) -> None:
        tab.add_field(max_grad=("Max Grad", "{:13.10f}"), after="iter")
        if self.timing:
            tab.add_field(t_ah=("AH", "{:5.2f}"), after="t")

    def reset(self) -> None:
        self._workspace = None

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
        workspace = self._ensure_workspace()

        with tab.add_timing("t_ah"):
            ah = orbital_only_augmented_hessian_step(
                ctx.intw,
                runtime.mo_coeff,
                ctx.mo,
                integrals,
                ci_result,
                workspace,
                self.eigen_opts,
            )
        mo_next, _ = apply_orbital_step_blocks(runtime.mo_coeff, ah.step, ctx.mo)

        if cycle % self.reorth_interval == 0:
            mo_next = reorthogonalize_blockwise(mo_next, ctx.overlap, ctx.mo)

        tab.add_value(max_grad=ah.gradient.max_orbital_gradient)
        return ConvergerResult(
            mo_coeff=mo_next,
            converged=(
                cycle > 1
                and abs(delta_energy) < self.energy_conv_thre
                and ah.gradient.max_orbital_gradient < self.conv_thre
            ),
        )

    def _ensure_workspace(self) -> AHOrbitalWorkspace:
        if self._workspace is not None:
            return self._workspace
        self._workspace = AHOrbitalWorkspace()
        return self._workspace
