from .parser import extract_all_signatures
from .filter import filter_functions, filter_classes
from .template_cpp import gen_cpp, gen_hpp
from .template_pyi import gen_pyi
from .template_lib import gen_lib
from .template_jlcxx import gen_cpp as gen_jlcxx, gen_hpp as gen_jlcxx_hpp
from .template_jllib import gen_lib as gen_jl_lib, gen_cmakelists, gen_jl_module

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

    jl_base = Path(environ.get("LIBTCJL_BASE", "../LibTeraChem.jl"))
    if not jl_base.exists() or not args.jl:
        return

    jlcxx = gen_jlcxx(args.box, args.prefix, fns, kls)
    jlcxx_hpp = gen_jlcxx_hpp(args.box)

    jlcxx_dir = jl_base / "cpp"
    (jlcxx_dir / f"{args.box}.cpp").write_text(jlcxx)
    (jlcxx_dir / f"{args.box}.hpp").write_text(jlcxx_hpp)


def handle_lib_command(args):
    """Generate library entrypoints."""
    boxes = [p.stem for p in Path("src").glob("*box.hpp")]
    types = [p.stem for p in Path("src/types").glob("*box.hpp")]
    lib = gen_lib(boxes, types)
    (Path("src") / "lib.cpp").write_text(lib)

    jl_base = Path(environ.get("LIBTCJL_BASE", "../LibTeraChem.jl"))
    if not jl_base.exists():
        return

    boxes = [p.stem for p in (jl_base / "cpp").glob("*box.cpp")]
    jl_module = gen_jl_module(boxes)
    jl_lib = gen_jl_lib(boxes)
    jl_cmakelists = gen_cmakelists(boxes)
    (jl_base / "src" / "LibTeraChem.jl").write_text(jl_module)
    (jl_base / "cpp" / "lib.cpp").write_text(jl_lib)
    (jl_base / "cpp" / "CMakeLists.txt").write_text(jl_cmakelists)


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
    box_parser.add_argument(
        "--jl",
        action=argparse.BooleanOptionalAction,
        help="Generate Julia binding, default to True",
        default=True,
    )
    box_parser.set_defaults(func=handle_box_command)

    lib_parser = subparsers.add_parser("lib", help="Generate library entrypoints")
    lib_parser.set_defaults(func=handle_lib_command)

    args = parser.parse_args()

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
