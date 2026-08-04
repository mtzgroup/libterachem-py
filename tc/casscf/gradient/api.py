from .target import resolve_gradient_target
from .contractions import build_gradient_contributions
from .protocol import GradientTarget
from ..session import CASSCFSession
from terachem_util.typing import NDArrayf64


def gradient(
    session: CASSCFSession, target: GradientTarget | None = None
) -> NDArrayf64:
    pre = session.pre_data
    result = session.result
    target = resolve_gradient_target(
        target, session.method, result.ci_result.state_weights
    )
    density, lagrangian = target.evaluate(session.intw, pre.hcore, pre.mo, result)
    return build_gradient_contributions(
        session.intw,
        result.mo_coeff,
        pre.mo,
        len(session.mol.geometry),
        result.ci_result.tpdm,
        density,
        lagrangian,
    ).total
