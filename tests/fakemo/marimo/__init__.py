"""A small stand-in for marimo, enough to execute a notebook's cells in tests.

It mimics the parts of marimo's behaviour the notebook relies on: cells run as code
blocks in a shared namespace, mo.stop, mo.state (callers are not re-run), UI elements
with values and on_change handlers (attributed to the cell that created them),
run_button resetting after a run, and mo.output.replace during a run.
"""

import contextlib


class _Runtime:
    def __init__(self):
        self.current = None  # index of the cell being run, or creator cell during a handler
        self.pending = {}  # state -> set of callers
        self.streams = {}  # cell -> list of outputs sent with mo.output.replace

    def reset(self):
        self.__init__()


RT = _Runtime()


class StopCell(Exception):
    def __init__(self, output=None):
        super().__init__("mo.stop")
        self.output = output


# ---------------------------------------------------------------- outputs
class Out:
    def __init__(self, typ, value, **kw):
        self.typ, self.value, self.kw = typ, value, kw

    def __repr__(self):
        return f"Out({self.typ}, {str(self.value)[:60]!r})"


def md(text):
    return Out("md", text)


class Html(Out):
    def __init__(self, text):
        super().__init__("html", text)


def hstack(items, **kw):
    return Out("hstack", list(items), **kw)


def vstack(items, **kw):
    return Out("vstack", list(items), **kw)


def callout(value, kind="neutral"):
    return Out("callout", value, kind=kind)


def accordion(items, **kw):
    return Out("accordion", dict(items), **kw)


def sidebar(item, footer=None, **kw):
    return Out("sidebar", item, footer=footer, **kw)


def download(data=None, filename=None, mimetype=None, label="Download", **kw):
    return Out("download", data, filename=filename, mimetype=mimetype, label=label)


def stop(predicate, output=None):
    if predicate:
        raise StopCell(output)


class _Output:
    def replace(self, obj):
        RT.streams.setdefault(RT.current, []).append(obj)

    def append(self, obj):
        RT.streams.setdefault(RT.current, []).append(obj)

    def clear(self):
        pass


output = _Output()


class _Spinner:
    def __init__(self, title=None, subtitle=None, **kw):
        self.title = title

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def update(self, title=None, subtitle=None):
        self.title = title


class _Status:
    spinner = _Spinner


status = _Status()


# ---------------------------------------------------------------- state
class _State:
    def __init__(self, value, allow_self_loops=False):
        self.value = value
        self.allow_self_loops = allow_self_loops


def state(value, allow_self_loops=False):
    st = _State(value, allow_self_loops)

    def getter():
        return st.value

    def setter(update):
        st.value = update(st.value) if callable(update) else update
        RT.pending.setdefault(st, set()).add(RT.current)

    getter._state = st
    setter._state = st
    return getter, setter


# ---------------------------------------------------------------- UI
class UIElement:
    def __init__(self, value=None, label="", on_change=None, **kw):
        self._value = value
        self.label = label
        self._on_change = on_change
        self.kw = kw
        self._cell = RT.current

    @property
    def value(self):
        return self._value

    def _frontend_set(self, v):
        self._value = v
        if self._on_change:
            self._on_change(self._value)

    def __repr__(self):
        return f"<{type(self).__name__} {self.label!r}={self._value!r}>"


class _Options(UIElement):
    def __init__(self, options, value=None, label="", on_change=None, **kw):
        self.options = dict(options) if isinstance(options, dict) else {o: o for o in options}
        if value is not None and value not in self.options:
            raise ValueError(f"value {value!r} is not among the options")
        super().__init__(value, label, on_change, **kw)

    @property
    def value(self):
        return None if self._value is None else self.options[self._value]

    @property
    def selected_key(self):
        return self._value

    def _frontend_set(self, key):
        if key not in self.options:
            raise ValueError(f"{key!r} not an option")
        super()._frontend_set(key)
        if self._on_change:
            pass


class _UI:
    class slider(UIElement):
        def __init__(self, start=0, stop=1, step=None, value=None, label="", on_change=None, **kw):
            value = start if value is None else value
            if not (start <= value <= stop):
                raise ValueError(f"slider value {value} outside [{start}, {stop}]")
            self.start, self.stop, self.step = start, stop, step
            super().__init__(value, label, on_change, **kw)

    class range_slider(UIElement):
        def __init__(self, start=0, stop=1, step=None, value=None, label="", on_change=None, **kw):
            super().__init__(list(value if value is not None else [start, stop]), label, on_change, **kw)

    class number(UIElement):
        def __init__(self, start=None, stop=None, step=None, value=None, label="", on_change=None, **kw):
            super().__init__(value if value is not None else start, label, on_change, **kw)

    class switch(UIElement):
        def __init__(self, value=False, label="", on_change=None, **kw):
            super().__init__(bool(value), label, on_change, **kw)

    class checkbox(UIElement):
        def __init__(self, value=False, label="", on_change=None, **kw):
            super().__init__(bool(value), label, on_change, **kw)

    class text(UIElement):
        def __init__(self, value="", placeholder="", label="", on_change=None, **kw):
            super().__init__(value, label, on_change, **kw)

    class text_area(UIElement):
        def __init__(self, value="", placeholder="", label="", on_change=None, **kw):
            super().__init__(value, label, on_change, **kw)

    class dropdown(_Options):
        pass

    class radio(_Options):
        pass

    class button(UIElement):
        def __init__(self, label="", value=None, on_click=None, on_change=None, **kw):
            self._on_click = on_click
            super().__init__(value, label, on_change, **kw)

        def _click(self):
            if self._on_click:
                self._value = self._on_click(self._value)
            if self._on_change:
                self._on_change(self._value)

    class run_button(UIElement):
        def __init__(self, label="", on_change=None, **kw):
            super().__init__(False, label, on_change, **kw)

    class file(UIElement):
        def __init__(self, filetypes=None, multiple=False, label="", on_change=None, **kw):
            super().__init__([], label, on_change, **kw)

        def contents(self, index=0):
            return self._value[index][1] if len(self._value) > index else None

        def name(self, index=0):
            return self._value[index][0] if len(self._value) > index else None

    class dictionary(UIElement):
        def __init__(self, elements, label="", on_change=None, **kw):
            self.elements = dict(elements)
            for e in self.elements.values():
                e._parent = self
            super().__init__(None, label, on_change, **kw)

        @property
        def value(self):
            return {k: e.value for k, e in self.elements.items()}

        def __getitem__(self, k):
            return self.elements[k]

        def __contains__(self, k):
            return k in self.elements

    class array(UIElement):
        def __init__(self, elements, label="", on_change=None, **kw):
            self.elements = list(elements)
            super().__init__(None, label, on_change, **kw)

        @property
        def value(self):
            return [e.value for e in self.elements]

        def __getitem__(self, i):
            return self.elements[i]


ui = _UI()


# ---------------------------------------------------------------- app
class App:
    def __init__(self, **kw):
        self.kw = kw
        self.cells = []

    def cell(self, fn=None, **kw):
        if fn is None:
            return lambda f: self.cell(f, **kw)
        self.cells.append(fn)
        return fn

    @property
    def setup(self):
        return contextlib.nullcontext()

    def run(self):
        raise RuntimeError("fake marimo cannot run apps")
