from .parser import extract_all_signatures
from .filter import filter_functions, filter_classes
from .template_cpp import gen_cpp, gen_hpp
from .template_pyi import gen_pyi
from .template_lib import gen_lib

import argparse
from os import environ
from pathlib import Path


def handle_box_command(args):
    """Generate bindings for a TeraChemm box."""
    header = args.header or f"{args.box}.h"
    fns, kls = extract_all_signatures(
        Path(environ.get("TeraChem_src", "..")) / f"{args.box}/src/{header}"
    )
    fns = filter_functions(fns)
    kls = filter_classes(kls)

    cpp = gen_cpp(args.box, args.prefix, header, fns, kls)
    hpp = gen_hpp(args.box)
    pyi = gen_pyi(args.prefix, fns, kls)

    pyidir = Path("terachem")
    (pyidir / f"{args.box}.pyi").write_text(pyi)
    srcdir = Path("src")
    (srcdir / f"{args.box}.cpp").write_text(cpp)
    (srcdir / f"{args.box}.hpp").write_text(hpp)


def handle_lib_command(args):
    """Generate src/lib.cpp."""
    boxes = [p.stem for p in Path("src").glob("*box.hpp")]
    types = [p.stem for p in Path("src/types").glob("*box.hpp")]
    lib = gen_lib(boxes, types)
    (Path("src") / "lib.cpp").write_text(lib)


def main():
    parser = argparse.ArgumentParser(
        description="Generate Python bindings for TeraChem components"
    )
    subparsers = parser.add_subparsers(dest="command", help="")

    box_parser = subparsers.add_parser(
        "box", help="Generate bindings for a TeraChem box"
    )
    box_parser.add_argument("box", help="Name of the TeraChem box")
    box_parser.add_argument("prefix", help="Function name common prefix to be stripped")
    box_parser.add_argument(
        "--header",
        help="Name of the header file to parse, default to <box>.h",
        default=None,
    )
    box_parser.set_defaults(func=handle_box_command)

    lib_parser = subparsers.add_parser("lib", help="Generate src/lib.cpp")
    lib_parser.set_defaults(func=handle_lib_command)

    args = parser.parse_args()

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
