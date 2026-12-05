"""Static checks for a marimo notebook file, mirroring marimo's own rules.

* every global name is defined by exactly one cell (setup names count as defined);
* every name a cell reads is defined somewhere (or is a builtin);
* the cell graph has no cycles;
* each cell function's arguments equal the names it reads from other cells, and its
  return tuple equals the names it defines (marimo regenerates these; --fix rewrites them);
* private names (leading underscore) read from inside nested functions are listed, so
  click-time handlers can be checked by hand (marimo may not keep cell-private names).

Usage: python tools/cellcheck.py notebook.py [--fix]
"""

import ast
import builtins
import symtable
import sys
import textwrap

BUILTINS = set(dir(builtins)) | {"__file__", "__name__"}


def cell_functions(tree):
    cells = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if isinstance(target, ast.Attribute) and target.attr == "cell":
                    cells.append(node)
    return cells


def setup_names(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, ast.With) and any(
            isinstance(i.context_expr, ast.Attribute) and i.context_expr.attr == "setup" for i in node.items
        ):
            for st in node.body:
                if isinstance(st, ast.Import):
                    names |= {(a.asname or a.name).split(".")[0] for a in st.names}
                elif isinstance(st, ast.ImportFrom):
                    names |= {a.asname or a.name for a in st.names}
                elif isinstance(st, ast.Assign):
                    for t in st.targets:
                        names |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
    return names


def body_source(lines, fn):
    body = fn.body
    if body and isinstance(body[-1], ast.Return):
        body = body[:-1]
    if not body:
        return ""
    start = body[0].lineno
    if body[0].__dict__.get("decorator_list"):
        start = min([start] + [d.lineno for d in body[0].decorator_list])
    end = body[-1].end_lineno
    return textwrap.dedent("\n".join(lines[start - 1 : end]))


class TopBinder(ast.NodeVisitor):
    """Names bound at a cell's top level (not inside functions, classes, lambdas or comprehensions)."""

    def __init__(self):
        self.names = set()

    def visit_FunctionDef(self, node):
        self.names.add(node.name)
        for d in node.decorator_list:
            self.visit(d)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.names.add(node.name)

    def visit_Lambda(self, node):
        pass

    def _skip(self, node):
        pass

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _skip

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self.names.add(node.id)

    def visit_Import(self, node):
        self.names |= {(a.asname or a.name).split(".")[0] for a in node.names}

    def visit_ImportFrom(self, node):
        self.names |= {a.asname or a.name for a in node.names}

    def visit_ExceptHandler(self, node):
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)


def analyze(code):
    """(defs, private_defs, refs, private_refs_in_nested)"""
    if not code.strip():
        return set(), set(), set(), set()
    binder = TopBinder()
    binder.visit(ast.parse(code))
    top = symtable.symtable(code, "<cell>", "exec")
    sym_bound = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported()}
    bound = binder.names
    refs, nested_private = set(), set()
    for s in top.get_symbols():
        n = s.get_name()
        if s.is_referenced() and n not in bound and n not in sym_bound:
            refs.add(n)

    def walk(table):
        for ch in table.get_children():
            for s in ch.get_symbols():
                n = s.get_name()
                if s.is_global() and s.is_referenced():
                    if n in bound:
                        if n.startswith("_"):
                            nested_private.add(n)
                    else:
                        refs.add(n)
            walk(ch)

    walk(top)
    defs = {n for n in bound if not n.startswith("_")}
    private = {n for n in bound if n.startswith("_")}
    return defs, private, refs, nested_private


def current_signature(fn):
    args = [a.arg for a in fn.args.args]
    ret = []
    if fn.body and isinstance(fn.body[-1], ast.Return) and fn.body[-1].value is not None:
        v = fn.body[-1].value
        ret = [e.id for e in v.elts] if isinstance(v, ast.Tuple) else ([v.id] if isinstance(v, ast.Name) else ["?"])
    return args, ret


def check(path, fix=False):
    src = open(path, encoding="utf-8").read()
    lines = src.split("\n")
    tree = ast.parse(src)
    setup = setup_names(tree)
    cells = cell_functions(tree)
    info = []
    for i, fn in enumerate(cells):
        defs, private, refs, nested_private = analyze(body_source(lines, fn))
        refs = refs - BUILTINS - setup
        info.append({"i": i, "fn": fn, "defs": defs, "refs": refs, "nested_private": nested_private})
    errors, warnings = [], []
    definer = {}
    for c in info:
        for d in c["defs"]:
            if d in setup:
                errors.append(f"cell {c['i']} (line {c['fn'].lineno}) redefines setup name {d!r}")
            if d in definer:
                errors.append(f"{d!r} defined in cells {definer[d]} and {c['i']} (line {c['fn'].lineno})")
            definer[d] = c["i"]
    for c in info:
        missing = sorted(r for r in c["refs"] if r not in definer)
        if missing:
            errors.append(f"cell {c['i']} (line {c['fn'].lineno}) reads undefined names: {missing}")
        c["deps"] = {definer[r] for r in c["refs"] if r in definer}
        if c["nested_private"]:
            warnings.append(f"cell {c['i']} (line {c['fn'].lineno}) nested functions read private names: {sorted(c['nested_private'])}")
    # cycles
    state = {}

    def visit(n, stack):
        state[n] = 1
        for d in info[n]["deps"]:
            if state.get(d) == 1:
                errors.append("cycle: " + " -> ".join(str(x) for x in stack + [d]))
            elif not state.get(d):
                visit(d, stack + [d])
        state[n] = 2

    for c in info:
        if not state.get(c["i"]):
            visit(c["i"], [c["i"]])
    mismatches = []
    for c in info:
        want_args = sorted(c["refs"] & set(definer))
        want_ret = sorted(c["defs"])
        have_args, have_ret = current_signature(c["fn"])
        if sorted(have_args) != want_args or sorted(have_ret) != want_ret:
            mismatches.append((c, want_args, want_ret, have_args, have_ret))
    if fix and mismatches:
        for c, want_args, want_ret, _a, _r in sorted(mismatches, key=lambda m: -m[0]["fn"].lineno):
            fn = c["fn"]
            if fn.body and isinstance(fn.body[-1], ast.Return):
                r = fn.body[-1]
                lines[r.lineno - 1 : r.end_lineno] = render_return(want_ret)
            else:
                end = fn.body[-1].end_lineno
                lines[end:end] = render_return(want_ret)
            first_body = fn.body[0].lineno
            if getattr(fn.body[0], "decorator_list", None):
                first_body = min([first_body] + [d.lineno for d in fn.body[0].decorator_list])
            lines[fn.lineno - 1 : first_body - 1] = render_def(want_args)
        open(path, "w", encoding="utf-8").write("\n".join(lines))
    return errors, warnings, mismatches, info


def render_def(args):
    one = f"def _({', '.join(args)}):"
    if len(one) <= 100:
        return [one]
    return ["def _("] + [f"    {a}," for a in args] + ["):"]


def render_return(names):
    if not names:
        return ["    return"]
    if len(names) == 1:
        return [f"    return ({names[0]},)"]
    one = f"    return ({', '.join(names)})"
    if len(one) <= 100:
        return [one]
    return ["    return ("] + [f"        {n}," for n in names] + ["    )"]


if __name__ == "__main__":
    path = sys.argv[1]
    fix = "--fix" in sys.argv
    errors, warnings, mismatches, info = check(path, fix)
    print(f"{len(info)} cells")
    for w in warnings:
        print("note:", w)
    for c, want_args, want_ret, have_args, have_ret in mismatches:
        print(f"signature {'fixed' if fix else 'differs'}: cell {c['i']} line {c['fn'].lineno}")
        if sorted(have_args) != want_args:
            print("   args  have", sorted(have_args), "\n         want", want_args)
        if sorted(have_ret) != want_ret:
            print("   return have", sorted(have_ret), "\n          want", want_ret)
    for e in errors:
        print("ERROR:", e)
    sys.exit(1 if errors or (mismatches and not fix) else 0)
