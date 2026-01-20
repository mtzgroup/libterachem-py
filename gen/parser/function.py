from clang.cindex import Token
from attrs import Factory, define

from .util import SupportsNext, m, n, clean_docs


@define
class Arg:
    arg_type: str
    name: str
    docs: list[str] = Factory(list)
    default: str | None = None


@define
class Function:
    return_type: str
    name: str
    args: list[Arg]
    docs: list[str] = Factory(list)
    namespaces: list[str] = Factory(list)

    def __repr__(self) -> str:
        name = "::".join([*self.namespaces, self.name])
        return f"{self.return_type} {name}({', '.join(f'{arg.arg_type} {arg.name}' for arg in self.args)})"


def parse_function(tokens: SupportsNext[Token]) -> Function:
    return_type = []
    while (t := n(tokens)) is not None:
        if m(t, "PUNCTUATION", "("):
            break
        return_type.append(t.spelling)
    function_name = return_type.pop()

    args = []
    current_arg = []
    current_docs = []
    current_default = None
    while (t := n(tokens)) is not None:
        match t.kind.name:
            case "KEYWORD":
                # const double* exps,
                # ^^^^^ ^^^^^^
                if t.spelling == "struct":
                    continue  # not needed for C++
                current_arg.append(t.spelling)
            case "PUNCTUATION" if t.spelling in ["*", "&"]:
                # const double* exps,
                #             ^
                current_arg.append(t.spelling)
            case "IDENTIFIER":
                # const double* exps,
                #               ^^^^
                current_arg.append(t.spelling)
            case "PUNCTUATION" if t.spelling == "::":
                # CIBox::CIBoxOptions CiBoxOpt
                #      ^^
                t = n(tokens)
                assert t and t.kind.name == "IDENTIFIER"
                current_arg[-1] += f"::{t.spelling}"
            case "PUNCTUATION" if t.spelling in ["[", "]"]:
                # int n_grid[3],
                #           ^ ^
                pass
            case "LITERAL":
                # int n_grid[3],
                #            ^
                current_arg[-2] += "*"  # NOTE: hack, degrade array to pointer
            case "PUNCTUATION" if t.spelling == "=":
                # int symmetry = 1,
                #              ^
                t = n(tokens)
                assert t and t.kind.name in ["LITERAL", "KEYWORD"]
                current_default = t.spelling
            case "PUNCTUATION" if t.spelling in [",", ")"]:
                if current_arg:
                    arg_name = current_arg.pop()
                    arg = Arg(
                        join_type(current_arg),
                        arg_name,
                        clean_docs(current_docs),
                        current_default,
                    )
                    args.append(arg)
                    current_arg, current_docs = [], []
                if t.spelling == ")":
                    t = n(tokens)
                    if m(t, "KEYWORD", "const"):  # const function
                        t = n(tokens)
                    assert m(t, "PUNCTUATION", ";")
                    break
            case "COMMENT":
                d = t.spelling
                if args and not current_arg:  # docs after ","
                    args[-1].docs.append(clean_docs([d])[0])
                elif current_arg:  # (usually) docs before ")"
                    current_docs.append(d)
            case _:
                raise NotImplementedError(
                    f"Unexpected token: {t.kind.name} {t.spelling}"
                )

    return Function(return_type=join_type(return_type), name=function_name, args=args)


def join_type(type_fragments: list[str]) -> str:
    return " ".join(type_fragments).replace(" *", "*").replace(" &", "&")
