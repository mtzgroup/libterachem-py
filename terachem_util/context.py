from terachem.types.cibox import ActiveSpaceInfo, CIBoxOptions
from .typing import NDArrayf64

import numpy as np
from attrs import define

from contextlib import contextmanager
from logging import getLogger
from typing import Callable, Protocol


logger = getLogger(__name__)


class TCBox(Protocol):
    def startup(self) -> None: ...

    def shutdown(self) -> None: ...


@contextmanager
def use(*boxes: TCBox):
    """Convience function to handle TeraChem Boxes startup and shutdown."""
    for box in boxes:
        box.startup()
    try:
        yield
    finally:
        for box in reversed(boxes):
            box.shutdown()


@define
class WrappedBox[T]:
    startup: Callable[[], None]
    shutdown: Callable[[], None]
    _inner: T

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def gpubox(
    gpus: list[int],
    n_stream_per_gpu: int = 1,
    mem: int = 128 * 8 * 1024 * 1024,  # 128 MiWords, 1GB
    align: int = 256,
) -> TCBox:
    from terachem import gpubox

    def _startup():
        logger.info("init gpubox...")
        gpubox.GPUBox.startup(
            len(gpus), np.array(gpus, dtype=int), n_stream_per_gpu, mem, mem, align
        )
        logger.info("init gpubox done")

    def _shutdown():
        gpubox.GPUBox.shutdown()

    return WrappedBox(_startup, _shutdown, gpubox.GPUBox)


def cibox(
    active_space_info: ActiveSpaceInfo,
    o_energy: NDArrayf64,
    nmo: int,
    cibox_opt: CIBoxOptions,
    e_core: float,
    h_frz: NDArrayf64,
    v_tuvw: NDArrayf64,
    use_davidson: bool,
) -> TCBox:
    from terachem import cibox as tc_cibox

    def _startup():
        tc_cibox.startup(
            active_space_info,
            o_energy,
            nmo,
            cibox_opt,
            e_core,
            h_frz,
            v_tuvw,
            use_davidson,
        )

    def _shutdown():
        tc_cibox.shutdown()

    return WrappedBox(_startup, _shutdown, tc_cibox)
