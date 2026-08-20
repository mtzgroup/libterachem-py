from .operator import build_state_specific_response_problem
from .relaxed_density import (
    RelaxedDensity,
    build_state_averaged_relaxed_density,
    build_state_specific_relaxed_density,
)
from .lagrangian import (
    build_state_averaged_lagrangian,
    build_state_specific_lagrangian,
)
from .solver import solve_linear_system
from .protocol import ActiveSpaceRDMs, CASSCFLagrangian, GradientTarget
from ..ci.direct import DirectCI
from ..ci.state_average import DynamicWeights
from ..ci.protocol import CISolver
from ..protocol import CASSCFResult, MOPartition
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64

from attrs import frozen


@frozen
class StateSpecificTarget:
    root_index: int
    cptol: float = 1.0e-6
    cpmax_iter: int = 100

    def evaluate(
        self,
        intw: IntWrapper,
        hcore: NDArrayf64,
        mo: MOPartition,
        result: CASSCFResult,
    ) -> tuple[RelaxedDensity, CASSCFLagrangian]:
        problem = build_state_specific_response_problem(
            intw, mo, result, self.root_index
        )
        rhs_vec = problem.operator.layout.pack(problem.rhs)
        solve_result = solve_linear_system(
            problem.operator, rhs_vec, self.cptol, self.cpmax_iter
        )
        assert solve_result.converged, "CASSCF gradient response solve did not converge"
        response = problem.operator.layout.unpack(solve_result.solution)
        density = build_state_specific_relaxed_density(
            mo,
            problem.reference_state,
            problem.response_space,
            problem.target_rdms,
            response,
        )
        lagrangian = build_state_specific_lagrangian(
            intw, hcore, mo, problem.reference_state, response, density
        )
        return density, lagrangian


@frozen
class StateAveragedTarget:
    def evaluate(
        self,
        intw: IntWrapper,
        hcore: NDArrayf64,
        mo: MOPartition,
        result: CASSCFResult,
    ) -> tuple[RelaxedDensity, CASSCFLagrangian]:
        target_rdms = ActiveSpaceRDMs(result.ci_result.opdm, result.ci_result.tpdm)
        density = build_state_averaged_relaxed_density(mo, target_rdms)
        lagrangian = build_state_averaged_lagrangian(intw, hcore, mo, result, density)
        return density, lagrangian


def resolve_gradient_target(
    target: GradientTarget | None,
    method: CISolver,
    state_weights: NDArrayf64,
) -> GradientTarget:
    if target is None:
        target = StateAveragedTarget()

    if isinstance(target, StateSpecificTarget):
        assert 0 <= target.root_index < len(state_weights), (
            "state-specific root_index out of range"
        )
        return target

    assert isinstance(target, StateAveragedTarget)
    assert isinstance(method, DirectCI), "state-averaged gradients require DirectCI"
    assert not isinstance(method.state_average, DynamicWeights), (
        "dynamic-weight state-averaged gradients are not supported"
    )
    return target
