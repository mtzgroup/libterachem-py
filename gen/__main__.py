"""Generate the TeraChem bindings from the box public headers.

    python -m gen HEADER_ROOT SPEC... [--types BOX...]
                  [--cpp-out DIR] [--py-out DIR] [--jl [DIR]] [--print-deps]

SPEC is `box:Prefix:header.h` (e.g. `intbox:IBox:intbox.h`): Prefix is the function-name
prefix stripped from the bindings, header.h the public header at HEADER_ROOT/box/header.h.
"""

from .parser import extract_all_signatures
from .filter import filter_functions, filter_classes
from .template_cpp import gen_cpp, gen_hpp
from .template_pyi import gen_pyi
from .template_lib import gen_lib
from .template_jlcxx import gen_cpp as gen_jlcxx, gen_hpp as gen_jlcxx_hpp
from .template_jllib import gen_lib as gen_jl_lib, gen_cmakelists, gen_jl_module

import argparse
import sys
from os import environ
from pathlib import Path


def main():
    # fmt: off
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("header_root", type=Path)
    p.add_argument("specs", nargs="+", metavar="box:PREFIX:HEADER")
    p.add_argument("--types", nargs="*", default=[], metavar="BOX", help="Boxes with hand-written type bindings (src/types/<box>.cpp)")
    p.add_argument("--cpp-out", type=Path, help="nanobind sources: <box>.cpp/.hpp, lib.cpp")
    p.add_argument("--py-out", type=Path, help="Python package: <box>.py shims, <box>.pyi stubs")
    p.add_argument("--jl", type=Path, nargs="?", const=environ.get("LIBTCJL_BASE"), metavar="DIR", help="LibTeraChem.jl checkout (DIR or $LIBTCJL_BASE)")
    p.add_argument("--print-deps", action="store_true", help="Print the parsed headers and gen's own sources, one per line")
    # fmt: on
    a = p.parse_args()
    a.jl = Path(a.jl) if a.jl else None

    specs = [s.split(":") for s in a.specs]
    boxes = [box for box, _, _ in specs]
    # The Julia side has no hand-written type bindings, so it skips the boxes that need them.
    jl_boxes = [box for box in boxes if box not in a.types]
    headers = [a.header_root / box / header for box, _, header in specs]

    for (box, prefix, header), path in zip(specs, headers):
        fns, kls = extract_all_signatures(path)
        fns, kls = filter_functions(fns), filter_classes(kls)
        if a.cpp_out:
            write(a.cpp_out / f"{box}.cpp", gen_cpp(box, prefix, header, fns, kls))
            write(a.cpp_out / f"{box}.hpp", gen_hpp(box))
        if a.py_out:
            write(a.py_out / f"{box}.pyi", gen_pyi(prefix, fns, kls))
            py = f"# Generated code. DO NOT EDIT.\nfrom terachem._core.{box} import *\n"
            write(a.py_out / f"{box}.py", py)
        if a.jl and box in jl_boxes:
            write(a.jl / "cpp" / f"{box}.cpp", gen_jlcxx(box, prefix, fns, kls))
            write(a.jl / "cpp" / f"{box}.hpp", gen_jlcxx_hpp(box))

    if a.cpp_out:
        write(a.cpp_out / "lib.cpp", gen_lib(boxes, a.types))
    if a.jl:
        write(a.jl / "src" / "LibTeraChem.jl", gen_jl_module(jl_boxes))
        write(a.jl / "cpp" / "lib.cpp", gen_jl_lib(jl_boxes))
        write(a.jl / "cpp" / "CMakeLists.txt", gen_cmakelists(jl_boxes))
    if a.print_deps:
        own = [
            m.__file__
            for n, m in sys.modules.items()
            if n.partition(".")[0] == "gen" and m.__file__
        ]
        print(*headers, *own, __file__, sep="\n")


def write(dest: Path, text: str):
    dest.write_text(text)


if __name__ == "__main__":
    main()
