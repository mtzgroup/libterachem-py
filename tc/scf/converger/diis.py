from .diis_impl import DIIS as DIISImpl
from .protocol import ConvergerResult, SCFContext
from ..util import Tabulator
from ..hf import RHFConverter, UHFConverter, ROHFConverter
from ..protocol import SCFMethod
from terachem_util.typing import FockLike, NDArrayf64, NDArrayf64pair

from attrs import define, field

from functools import singledispatch


@define
class DIIS[FockT: FockLike, EffFockT: FockLike]:
    diis: DIISImpl[EffFockT] = field(init=False)
    max_vec: int = 10
    conv_thre: float = 1.0e-6
    timing: bool = False

    def __attrs_post_init__(self):
        self.diis = DIISImpl(max_vec=self.max_vec)

    def _hook_scf_prerun(self, tab: Tabulator) -> None:
        tab.add_field(dmax=("DIIS error", "{:13.10f}"), after="iter")
        if self.timing:
            tab.add_field(
                t_diis=("DIIS", "{:5.2f}"), t_diag=("Diag", "{:5.2f}"), after="t"
            )

    def reset(self) -> None:
        self.diis.reset()

    def step(
        self,
        ctx: SCFContext[FockT, EffFockT],
        fock: FockT,
        energy: float,
        den: FockT,
        cycle: int,
        tab: Tabulator,
    ) -> ConvergerResult[FockT, EffFockT]:
        method, s, x = ctx
        with tab.add_timing("t_diis"):
            error = compute_error(method, fock, den, s, x)
            fock_d = method.effective_fock(fock, s, x, cycle)
            self.diis.add_iteration(fock_d, error)
            dmax = self.diis.get_latest_dmax()
            fock_p = self.diis.extrapolate_fock()

        with tab.add_timing("t_diag"):
            eps, mo_coeff = method.diagonalize(fock_p, x)
            den_p = method.build_density(mo_coeff, cycle)

        tab.add_value(dmax=dmax)
        return ConvergerResult(
            den=den_p,
            mo_energy=eps,
            mo_coeff=mo_coeff,
            converged=dmax < self.conv_thre,
        )


@singledispatch
def compute_error[FockT: FockLike, EffFockT: FockLike](
    method: SCFMethod[FockT, EffFockT], fock: FockT, den: FockT, s, x
) -> EffFockT:
    raise NotImplementedError(f"Unsupported method: {method.__class__.__name__}")


@compute_error.register(RHFConverter)
def _(method, fock: NDArrayf64, den: NDArrayf64, s, x) -> NDArrayf64:
    return DIISImpl.compute_error(fock, den, s, x)


@compute_error.register(UHFConverter)
def _(method, fock: NDArrayf64pair, den: NDArrayf64pair, s, x) -> NDArrayf64pair:
    (fa, fb), (da, db) = fock, den
    return DIISImpl.compute_error(fa, da, s, x), DIISImpl.compute_error(fb, db, s, x)


@compute_error.register(ROHFConverter)
def _(method, fock: NDArrayf64pair, den: NDArrayf64pair, s, x) -> NDArrayf64:
    (fa, fb), (da, db) = fock, den
    return DIISImpl.compute_error(fa, da, s, x) + DIISImpl.compute_error(fb, db, s, x)
