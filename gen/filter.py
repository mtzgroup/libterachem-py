from .parser.function import Function
from .parser.klass import Class
from .util import TYPE_CPP2PY

from logging import getLogger

logger = getLogger(__name__)

ALLOWED_TYPES = set(TYPE_CPP2PY.keys())
# TODO: get rid of bare double** return values
RV_ALLOWED_TYPES = ALLOWED_TYPES - {"double**"}


def _check_types(fn: Function) -> bool:
    r = fn.return_type.removeprefix("const ") in RV_ALLOWED_TYPES and all(
        arg.arg_type.removeprefix("const ") in ALLOWED_TYPES for arg in fn.args
    )
    if not r:
        logger.warning(f"Unsupported types, skipping function {fn}")
    return r


def filter_functions(fns: list[Function]) -> list[Function]:
    return list(filter(_check_types, fns))


def filter_classes(kls: list[Class]) -> list[Class]:
    for kl in kls:
        # NOTE: We only support static methods for now
        kl.methods = [mt for mt in kl.methods if mt.is_static and _check_types(mt)]
    return [kl for kl in kls if kl.methods]
