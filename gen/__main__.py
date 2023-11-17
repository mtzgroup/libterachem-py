from .parser import extract_all_signatures
from .filter import filter_functions, filter_classes
from .template_cpp import gen_cpp, gen_hpp
from .template_pyi import gen_pyi

from sys import argv
from os import environ
from pathlib import Path

if __name__ == "__main__":
    box, prefix = argv[1:]

    fns, kls = extract_all_signatures(
        Path(environ.get("TeraChem_src", "..")) / f"{box}/src/{box}.h"
    )
    fns = filter_functions(fns)
    kls = filter_classes(kls)

    cpp = gen_cpp(box, prefix, fns, kls)
    hpp = gen_hpp(box)
    pyi = gen_pyi(prefix, fns, kls)

    pyidir = Path("terachem")
    (pyidir / f"{box}.pyi").write_text(pyi)
    srcdir = Path("src")
    (srcdir / f"{box}.cpp").write_text(cpp)
    (srcdir / f"{box}.hpp").write_text(hpp)
