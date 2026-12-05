"""Run a marimo notebook's cells with the fake marimo, and simulate a person using it."""

import ast
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "fakemo"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import cellcheck  # noqa: E402
import marimo as fake  # noqa: E402

NOTEBOOK = os.path.join(ROOT, "steer_studio.py")


class Notebook:
    def __init__(self, path=NOTEBOOK, max_rounds=50):
        fake.RT.reset()
        self.max_rounds = max_rounds
        spec = importlib.util.spec_from_file_location("nb_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        src = open(path, encoding="utf-8").read()
        lines = src.split("\n")
        tree = ast.parse(src)
        setup = cellcheck.setup_names(tree)
        self.G = {n: getattr(mod, n) for n in setup}
        self.cells = []
        for i, fn in enumerate(cellcheck.cell_functions(tree)):
            code = cellcheck.body_source(lines, fn)
            defs, _private, refs, _np = cellcheck.analyze(code)
            refs = refs - cellcheck.BUILTINS - setup
            body = ast.parse(code).body if code.strip() else []
            last = body.pop() if body and isinstance(body[-1], ast.Expr) else None
            self.cells.append(
                {
                    "i": i,
                    "line": fn.lineno,
                    "defs": defs,
                    "refs": refs,
                    "exec": compile(ast.Module(body=body, type_ignores=[]), f"<cell {i} line {fn.lineno}>", "exec"),
                    "eval": compile(ast.Expression(last.value), f"<cell {i} line {fn.lineno}>", "eval") if last else None,
                }
            )
        definer = {d: c["i"] for c in self.cells for d in c["defs"]}
        for c in self.cells:
            c["deps"] = {definer[r] for r in c["refs"] if r in definer}
        self.children = {c["i"]: set() for c in self.cells}
        for c in self.cells:
            for d in c["deps"]:
                self.children[d].add(c["i"])
        self.order = self._topo()
        self.outputs, self.stopped, self.runs = {}, set(), {}
        self._run(set(range(len(self.cells))))

    # ------------------------------------------------------------ graph
    def _topo(self):
        seen, order = set(), []

        def visit(n):
            if n in seen:
                return
            seen.add(n)
            for d in self.cells[n]["deps"]:
                visit(d)
            order.append(n)

        for c in self.cells:
            visit(c["i"])
        return order

    def _with_descendants(self, cells):
        out, todo = set(cells), list(cells)
        while todo:
            for ch in self.children[todo.pop()]:
                if ch not in out:
                    out.add(ch)
                    todo.append(ch)
        return out

    def readers_of(self, names):
        return {c["i"] for c in self.cells if c["refs"] & set(names)}

    # ------------------------------------------------------------ running
    def _exec(self, i):
        c = self.cells[i]
        fake.RT.current = i
        env = dict(self.G)
        try:
            exec(c["exec"], env)
            out = eval(c["eval"], env) if c["eval"] else None
        except fake.StopCell as s:
            self.outputs[i] = s.output
            self.stopped.add(i)
            for d in c["defs"]:
                self.G.pop(d, None)
            return
        finally:
            fake.RT.current = None
            for k in [k for k in env if k.startswith("_") and not k.startswith("__")]:
                del env[k]  # marimo does not keep cell-private names
        self.stopped.discard(i)
        self.outputs[i] = out
        self.runs[i] = self.runs.get(i, 0) + 1
        for d in c["defs"]:
            self.G[d] = env[d]

    def _run(self, cells):
        todo = self._with_descendants(cells)
        for i in self.order:
            if i not in todo:
                continue
            if any(d in self.stopped for d in self.cells[i]["deps"]):
                self.stopped.add(i)
                self.outputs[i] = None
                for d in self.cells[i]["defs"]:
                    self.G.pop(d, None)
                continue
            self._exec(i)
        self._settle()

    def _settle(self):
        for _ in range(self.max_rounds):
            if not fake.RT.pending:
                return
            pending, fake.RT.pending = fake.RT.pending, {}
            rerun = set()
            for st, callers in pending.items():
                names = [n for n, v in self.G.items() if callable(v) and getattr(v, "_state", None) is st and n.startswith("get_")]
                readers = self.readers_of(names)
                if not st.allow_self_loops:
                    readers -= callers
                rerun |= readers
            if rerun:
                self._run_no_settle(rerun)
        raise RuntimeError("state updates did not settle (possible loop)")

    def _run_no_settle(self, cells):
        todo = self._with_descendants(cells)
        for i in self.order:
            if i in todo:
                if any(d in self.stopped for d in self.cells[i]["deps"]):
                    self.stopped.add(i)
                    continue
                self._exec(i)

    # ------------------------------------------------------------ a person using it
    def el(self, name, key=None):
        e = self.G[name]
        return e[key] if key is not None else e

    def set(self, name, value, key=None):
        """Change a UI element the way the browser would (for dropdown/radio: the option label)."""
        owner = self.G[name]
        target = owner[key] if key is not None else owner
        fake.RT.current = owner._cell
        try:
            if isinstance(target, fake._Options):
                if value not in target.options:
                    raise ValueError(f"{value!r} not in {list(target.options)}")
                target._value = value
            else:
                target._value = value
            if key is not None and owner._on_change:
                owner._on_change(owner.value)
            elif key is None and owner._on_change:
                owner._on_change(owner.value)
        finally:
            fake.RT.current = None
        self._after_interaction(name)

    def click(self, name):
        e = self.G[name]
        if isinstance(e, fake.ui.run_button):
            e._value = True
            self._run(self.readers_of([name]))
            e._value = False
            return
        fake.RT.current = e._cell
        try:
            e._click()
        finally:
            fake.RT.current = None
        self._after_interaction(name)

    def _after_interaction(self, name):
        cells = self.readers_of([name])
        pending, fake.RT.pending = fake.RT.pending, {}
        for st, callers in pending.items():
            names = [n for n, v in self.G.items() if callable(v) and getattr(v, "_state", None) is st and n.startswith("get_")]
            readers = self.readers_of(names)
            if not st.allow_self_loops:
                readers -= callers
            cells |= readers
        self._run(cells)

    # ------------------------------------------------------------ inspection
    def state(self, name):
        return self.G["get_" + name]()

    def output_of_line(self, def_name):
        for c in self.cells:
            if def_name in c["defs"]:
                return self.outputs.get(c["i"])

    def cell_defining(self, name):
        for c in self.cells:
            if name in c["defs"]:
                return c["i"]

    def cell_reading(self, *names):
        """The single cell whose refs include all names (for outputs of action cells)."""
        hits = [c["i"] for c in self.cells if set(names) <= c["refs"]]
        assert len(hits) == 1, (names, hits)
        return hits[0]


def text_of(obj):
    """All text inside a (fake) output tree."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, fake.Out):
        v = obj.value
        if isinstance(v, (list, tuple)):
            return " ".join(text_of(x) for x in v)
        if isinstance(v, dict):
            return " ".join(f"{k} {text_of(x)}" for k, x in v.items())
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")
        return text_of(v)
    if isinstance(obj, fake.UIElement):
        return str(obj.label)
    return str(obj)
