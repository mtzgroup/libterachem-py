import numpy as np

from contextlib import contextmanager
from logging import getLogger
from typing import Protocol

logger = getLogger(__name__)


class TCBox(Protocol):
    def startup(self) -> None:
        ...

    def shutdown(self) -> None:
        ...


@contextmanager
def use(box: TCBox):
    """Convience function to handle TeraChem Box startup and shutdown."""
    box.startup()
    try:
        yield
    finally:
        box.shutdown()


@contextmanager
def use_gpubox(
    gpus: list[int],
    n_stream_per_gpu: int = 1,
    mem: int = 128 * 8 * 1024 * 1024,  # 128 MiWords, 1GB
    align: int = 256,
):
    """Convience function to handle GPUBox startup and shutdown."""
    from terachem import gpubox

    logger.info("init gpubox...")
    gpubox.GPUBox.startup(
        len(gpus), np.array(gpus, dtype=int), n_stream_per_gpu, mem, mem, align
    )
    logger.info("init gpubox done")
    try:
        yield
    finally:
        gpubox.GPUBox.shutdown()
