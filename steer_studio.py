# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "torch",
#     "transformers>=5.3",
#     "accelerate",
#     "huggingface-hub",
#     "numpy",
# ]
# ///
"""Steer Studio: write a story with a strong open model while steering its activations.

A marimo notebook for molab. Everything runs inside the marimo editor: no server,
no tunnel, no outside interface, no secrets. MIT licence.
Inspired by Spaceship IDE (Chuanqi Sun, MIT) and steer (Harish Kotra, MIT);
independent implementation, no code copied.
"""

import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium", app_title="Steer Studio")

with app.setup:
    import marimo as mo
    import contextlib
    import functools
    import gc
    import html
    import json
    import os
    import random
    import re
    import shutil
    import threading
    import time
    from collections import Counter
    from fnmatch import fnmatch


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 🚀 Steer Studio

    **Write a story with a strong open model while you steer *how* it writes, by pushing on the model's own activations instead of only asking it.**

    **Every time:** open your app link (Share → App). The model starts by itself; when the bar below is full (about 3 minutes for the 27B), type a premise, set the dials in the **left sidebar** and press **✍ Write**. Drag the **⏱ time knob** under the story back to un-write the future and write a new one.

    **First time only, in a new copy:** click the specs button at the top (*4 CPU · 32 GiB*) → *GPU* → **RTX Pro 6000 (Blackwell)** → **Apply and restart**, then press ▶ at the bottom right once.

    *Tip:* press `Ctrl + .` for the app view, which hides the code. *Privacy:* molab notebooks are public but unlisted, and anyone with **your** notebook's link can see its last outputs, so don't pass your own link around if the story is private.
    """)
    return


@app.cell(hide_code=True)
def _(environment_report):
    env = environment_report()
    _ok = bool(env["gpu"] and env["cuda_ok"] and env["qwen35"])
    _gpu = (
        f"✅ {env['gpu']} · {env['gpu_mem_gb']:.0f} GB"
        if env["gpu"] and env["cuda_ok"]
        else ("⚠️ found, but a test calculation failed" if env["gpu"] else "❌ none: turn it on (step 1) or use Practice mode")
    )
    _tf = (
        f"✅ {env['transformers']} (knows Qwen3.5)"
        if env["qwen35"]
        else (f"⚠️ {env['transformers']}: too old for Qwen3.5" if env["transformers"] else "❌ missing")
    )
    _disk = ("no limit reported" if env["disk_free_gb"] > 1e6 else f"{env['disk_free_gb']:.0f} GB") if env["disk_free_gb"] is not None else "unknown"
    _rows = [("GPU", _gpu), ("PyTorch", env["torch"] or "❌ missing"), ("transformers", _tf), ("Free disk for models", _disk)]
    _table = "".join(f"<tr><td style='padding:2px 12px 2px 0'><b>{html.escape(a)}</b></td><td>{html.escape(b)}</td></tr>" for a, b in _rows)
    _notes = "".join(f"<li>{html.escape(n)}</li>" for n in env["notes"])
    mo.accordion(
        {
            ("System check: ✅ ready" if _ok else "System check: ⚠️ see details"): mo.Html(
                f"<table style='font-size:.9rem'>{_table}</table>" + (f"<ul style='font-size:.8rem'>{_notes}</ul>" if _notes else "")
            )
        }
    )
    return (env,)


@app.cell(hide_code=True)
def _(MODEL_CHOICES, env, ui_make):
    _keys = list(MODEL_CHOICES)
    _default = _keys[0] if (env["gpu"] and env["cuda_ok"]) else _keys[-1]
    model_dd = ui_make(mo.ui.dropdown, options=MODEL_CHOICES, value=_default, label="Model")
    other_model = ui_make(mo.ui.text, value="", placeholder="optional: any other Hugging Face model id", label="or")
    load_btn = ui_make(mo.ui.button, label="▶ Start model", value=0, on_click=lambda v: v + 1, kind="success")
    auto_sw = ui_make(mo.ui.switch, value=bool(env["gpu"] and env["cuda_ok"]), label="start automatically when opened")
    mo.vstack(
        [
            mo.md("## 1 · Model"),
            mo.hstack([model_dd, other_model, load_btn], justify="start", align="end", wrap=True),
            auto_sw,
        ]
    )
    return auto_sw, load_btn, model_dd, other_model


@app.cell(hide_code=True)
def _(
    StartProgress,
    clicks,
    engine_status,
    env,
    error_view,
    get_auto,
    get_bank,
    get_engine,
    load_btn,
    load_engine,
    model_dd,
    new_click,
    other_model,
    progress_view,
    set_engine,
):
    _clicked = new_click(load_btn, "load", clicks)
    _auto = get_auto() > clicks.get("auto_seen", 0)
    clicks["auto_seen"] = get_auto()
    mo.stop(not (_clicked or _auto), engine_status(get_engine()))
    _choice = (other_model.value or "").strip() or model_dd.value
    _old = get_engine()
    mo.stop(
        _old is not None and _old.model_id == _choice,
        mo.vstack([mo.callout(mo.md("Already loaded in this session: just write."), kind="success"), engine_status(_old)]),
    )
    if _old is not None:
        set_engine(None)
        _old.unload()

    _tracker = StartProgress()

    def _progress(stage, done, total, note=""):
        _tracker.update(stage, done, total, note)
        mo.output.replace(progress_view(_tracker))

    try:
        _engine = load_engine(_choice, get_bank(), _progress, env)
    except Exception as _e:
        gc.collect()
        _oom = "out of memory" in str(_e).lower() or "GPU is already full" in str(_e)
        mo.stop(
            True,
            mo.vstack(
                ([mo.callout(mo.md(
                    "**The GPU memory is full.** Close every tab of this notebook, then in molab → *Your work* → "
                    "this notebook → **⋯ → Shutdown notebook**, wait a minute and open the app link **in one tab only**."
                ), kind="warn")] if _oom else [])
                + [error_view("Loading failed", _e)]
            ),
        )
    set_engine(_engine)
    engine_status(_engine)
    return


@app.cell(hide_code=True)
def _(get_bank, get_pins, get_vals, set_pins, set_vals, slider_value, ui_make):
    _bank = get_bank()
    _vals = get_vals()
    _pins = set(get_pins())
    dial_ui = mo.ui.dictionary(
        {
            d["name"]: ui_make(
                mo.ui.slider,
                start=-2.0,
                stop=2.0,
                step=0.05,
                value=slider_value(_vals.get(d["name"], 0.0)),
                label=f"**{d['name']}** · {d['left']} ↔ {d['right']}",
                debounce=True,
                show_value=True,
                full_width=True,
            )
            for d in _bank
        },
        on_change=lambda v: set_vals(lambda old: {**old, **{k: float(x) for k, x in v.items()}}),
    )
    pin_ui = mo.ui.dictionary(
        {d["name"]: mo.ui.checkbox(value=d["name"] in _pins, label="📌") for d in _bank},
        on_change=lambda v: set_pins(sorted(k for k, x in v.items() if x)),
    )
    return dial_ui, pin_ui


@app.cell(hide_code=True)
def _(get_gain, set_gain, slider_value, ui_make):
    gain_ui = ui_make(
        mo.ui.slider,
        start=0.0,
        stop=3.0,
        step=0.05,
        value=slider_value(get_gain(), 0.0, 3.0),
        on_change=set_gain,
        label="**Overall strength** (multiplies every dial)",
        debounce=True,
        show_value=True,
        full_width=True,
    )
    return (gain_ui,)


@app.cell(hide_code=True)
def _(ui_make):
    guard_ui = ui_make(mo.ui.switch, value=True, label="Coherence guard")
    guard_thr = ui_make(
        mo.ui.slider,
        start=1.5,
        stop=8.0,
        step=0.1,
        value=4.0,
        label="guard limit (lower = stricter)",
        debounce=True,
        show_value=True,
        full_width=True,
    )
    return guard_thr, guard_ui


@app.cell(hide_code=True)
def _(get_presets, ui_make):
    _names = list(get_presets())
    preset_dd = ui_make(mo.ui.dropdown, options=_names, value=_names[0] if _names else None, label="Preset")
    preset_name = ui_make(mo.ui.text, value="", placeholder="name for the current dials", label="Save as")
    return preset_dd, preset_name


@app.cell(hide_code=True)
def _(
    apply_preset,
    get_bank,
    get_pins,
    get_presets,
    get_vals,
    nonzero,
    preset_dd,
    preset_name,
    set_presets,
    set_vals,
    ui_make,
):
    def _load(_v):
        _p = get_presets().get(preset_dd.value)
        if _p is not None:
            set_vals(functools.partial(apply_preset, pins=get_pins(), preset=_p, names=[d["name"] for d in get_bank()]))

    def _reset(_v):
        set_vals(functools.partial(apply_preset, pins=get_pins(), preset={}, names=[d["name"] for d in get_bank()]))

    def _save(_v):
        _nm = (preset_name.value or "").strip()
        if _nm:
            _cur = nonzero(get_vals())
            set_presets(lambda ps: {**ps, _nm: _cur})

    def _delete(_v):
        _nm = preset_dd.value
        if _nm:
            set_presets(lambda ps: {k: v for k, v in ps.items() if k != _nm})

    preset_load_btn = ui_make(mo.ui.button, label="Load preset", value=0, on_click=lambda v: v + 1, on_change=_load)
    preset_del_btn = ui_make(mo.ui.button, label="Delete", value=0, on_click=lambda v: v + 1, on_change=_delete, kind="danger")
    preset_save_btn = ui_make(mo.ui.button, label="Save", value=0, on_click=lambda v: v + 1, on_change=_save)
    reset_btn = ui_make(mo.ui.button, label="Reset dials to 0 (pins stay)", value=0, on_click=lambda v: v + 1, on_change=_reset)
    return preset_del_btn, preset_load_btn, preset_save_btn, reset_btn


@app.cell(hide_code=True)
def _(
    dial_ui,
    gain_ui,
    get_bank,
    get_pins,
    guard_thr,
    guard_ui,
    pin_ui,
    preset_dd,
    preset_del_btn,
    preset_load_btn,
    preset_name,
    preset_save_btn,
    reset_btn,
):
    _pins = set(get_pins())
    _bank = sorted(get_bank(), key=lambda d: d["name"] not in _pins)
    _rows = [mo.hstack([dial_ui[d["name"]], pin_ui[d["name"]]], widths=[6, 1], align="center") for d in _bank]
    mo.sidebar(
        [
            mo.md("### 🎛 Dials"),
            gain_ui,
            mo.md("<small>Right = the right-hand word. 📌 keeps a dial when you reset, load a preset or rewind.</small>"),
            *_rows,
            reset_btn,
            mo.md("---"),
            guard_ui,
            guard_thr,
            mo.md("---"),
            preset_dd,
            mo.hstack([preset_load_btn, preset_del_btn], justify="start"),
            mo.hstack([preset_name, preset_save_btn], justify="start", align="end"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(set_story, ui_make, user_entries):
    premise = ui_make(
        mo.ui.text_area,
        value="",
        placeholder="What is the story about? e.g. A lighthouse keeper finds a letter addressed to her, dated fifty years in the future.",
        label="Premise (optional)",
        full_width=True,
    )
    n_sent = ui_make(mo.ui.slider, start=1, stop=8, step=1, value=3, label="sentences per press", show_value=True)
    temp_ui = ui_make(mo.ui.slider, start=0.1, stop=1.5, step=0.05, value=0.85, label="creativity", show_value=True)
    mode_radio = ui_make(
        mo.ui.radio,
        options={
            "Real steering (activations)": "real",
            "Instruction only (prompt)": "instruction",
            "Both": "both",
            "Off (plain model)": "off",
        },
        value="Real steering (activations)",
        label="How the dials act",
        inline=True,
    )
    write_btn = ui_make(mo.ui.button, label="✍ Write", value=0, on_click=lambda v: v + 1, kind="success")
    view_sw = ui_make(mo.ui.switch, value=True, label="🚀 Spaceship view")
    own_text = ui_make(mo.ui.text_area, value="", placeholder="…or type your own sentence(s) and press Add", full_width=True)
    add_btn = ui_make(
        mo.ui.button,
        label="➕ Add my text",
        value=0,
        on_click=lambda v: v + 1,
        on_change=lambda _v: set_story(lambda s: s + user_entries(own_text.value, s)),
    )
    mo.vstack(
        [
            mo.md("## 2 · Write"),
            premise,
            mode_radio,
            mo.hstack([n_sent, temp_ui, write_btn, view_sw], justify="start", align="center", wrap=True),
            mo.hstack([own_text, add_btn], widths=[5, 1], align="end"),
        ]
    )
    return (add_btn, mode_radio, n_sent, own_text, premise, temp_ui, view_sw, write_btn)


@app.cell(hide_code=True)
def _(
    cfg,
    clicks,
    error_view,
    get_bank,
    get_engine,
    get_note,
    get_story,
    get_vals,
    knob,
    mode_radio,
    n_sent,
    new_click,
    premise,
    read_sentences,
    set_note,
    set_redo,
    set_story,
    spaceship_view,
    story_view,
    write_btn,
    write_passage,
):
    _engine = get_engine()
    _story = get_story()
    _cut = min(int(knob.value or 0), len(_story))
    _bank = get_bank()

    def _pane(story, live="", status=""):
        if cfg["spaceship"]:
            return spaceship_view(story, _engine, _bank, live=live, status=status, cut=min(_cut, len(story)))
        return story_view(story, _engine, live=live, status=status, numbers=cfg["numbers"], cut=min(_cut, len(story)))

    _base = _pane(_story, status=get_note())
    mo.stop(not new_click(write_btn, "write", clicks), _base)
    mo.stop(
        _engine is None,
        mo.vstack([mo.callout(mo.md("Load a model first (or choose **Practice mode**)."), kind="warn"), _base]),
    )

    _kept = _story[:_cut]

    def _live(text, status=""):
        mo.output.replace(_pane(_kept, live=text, status=status or "writing…"))

    try:
        _r = write_passage(_engine, _kept, premise.value, get_bank(), get_vals(), cfg, mode_radio.value, int(n_sent.value), on_live=_live)
    except Exception as _e:
        mo.stop(True, mo.vstack([error_view("Writing failed", _e), _base]))
    _new = _kept + _r["entries"]
    try:  # the dials also read each new sentence (shown as margin notes)
        for _e, _rd in zip(_r["entries"], read_sentences(_engine, _new, premise.value, _bank, cfg, start=len(_kept))):
            _e["read"] = _rd
    except Exception:
        pass
    set_story(_new)
    set_redo(list(_story))
    set_note(_r["summary"])
    _cut = len(_new)
    _pane(_new, status=_r["summary"])
    return


@app.cell(hide_code=True)
def _(get_story, ui_make):
    _story = get_story()
    knob = ui_make(
        mo.ui.slider,
        start=0,
        stop=max(len(_story), 1),
        step=1,
        value=len(_story),
        label="⏱ **Time knob**: drag back to un-write the future (it fades), then ✍ Write a new one",
        show_value=True,
        full_width=True,
    )
    restore_cb = ui_make(mo.ui.checkbox, value=True, label="when cutting, restore the dials used there")
    return (knob, restore_cb)


@app.cell(hide_code=True)
def _(
    apply_preset,
    get_bank,
    get_pins,
    get_redo,
    get_story,
    knob,
    restore_cb,
    set_redo,
    set_story,
    set_vals,
    ui_make,
):
    def _rewind(_v):
        _k = int(knob.value or 0)
        _s = get_story()
        if _k >= len(_s):
            return
        _kept = _s[:_k]
        set_redo(list(_s))
        set_story(_kept)
        _last = _kept[-1] if _kept else None
        if restore_cb.value and _last and _last.get("by") == "model":
            _names = [d["name"] for d in get_bank()]
            set_vals(functools.partial(apply_preset, pins=get_pins(), preset=_last.get("vals") or {}, names=_names))

    def _undo(_v):
        _r = get_redo()
        if _r:
            _now = get_story()
            set_story(list(_r))
            set_redo(list(_now))

    def _clear(_v):
        _s = get_story()
        if _s:
            set_redo(_s)
            set_story([])

    rewind_btn = ui_make(mo.ui.button, label="✂ Cut here", value=0, on_click=lambda v: v + 1, on_change=_rewind)
    undo_btn = ui_make(mo.ui.button, label="↩ Undo last change", value=0, on_click=lambda v: v + 1, on_change=_undo)
    clear_btn = ui_make(mo.ui.button, label="🗑 New story", value=0, on_click=lambda v: v + 1, on_change=_clear, kind="danger")
    mo.vstack([knob, mo.hstack([restore_cb, rewind_btn, undo_btn, clear_btn], justify="start", align="center", wrap=True)])
    return (clear_btn, rewind_btn, undo_btn)


@app.cell(hide_code=True)
def _(ui_make):
    _modes = {"Real steering": "real", "Instruction only": "instruction", "Both": "both", "Off (plain model)": "off"}
    cmp_a = ui_make(mo.ui.dropdown, options=_modes, value="Real steering", label="Version A")
    cmp_b = ui_make(mo.ui.dropdown, options=_modes, value="Off (plain model)", label="Version B")
    blind_sw = ui_make(mo.ui.switch, value=True, label="blind test")
    cmp_btn = ui_make(mo.ui.button, label="⚖ Write both versions", value=0, on_click=lambda v: v + 1)
    mo.vstack(
        [
            mo.md(
                "## 3 · Compare & blind test\n"
                "Writes the next sentences twice from the same point with the same random seed, so the only difference is how the dials act. "
                "In a blind test the two come in random order: keep the one that better matches your dials, then it is revealed."
            ),
            mo.hstack([cmp_a, cmp_b, blind_sw, cmp_btn], justify="start", align="end", wrap=True),
        ]
    )
    return blind_sw, cmp_a, cmp_b, cmp_btn


@app.cell(hide_code=True)
def _(
    MODE_LABELS,
    blind_sw,
    cfg,
    clicks,
    cmp_a,
    cmp_b,
    cmp_btn,
    compare_pair,
    error_view,
    get_bank,
    get_engine,
    get_story,
    get_vals,
    n_sent,
    new_click,
    premise,
    set_cands,
    shown,
    two_column_view,
):
    mo.stop(not new_click(cmp_btn, "compare", clicks), shown.get("compare"))
    _engine = get_engine()
    mo.stop(_engine is None, mo.callout(mo.md("Load a model first."), kind="warn"))
    _story = get_story()
    _blind = bool(blind_sw.value)
    _box = {"a": "", "b": ""}

    def _render(note, live):
        if _blind:
            return mo.md(f"*{note}* (hidden until both are done)")
        return two_column_view(f"A · {MODE_LABELS[cmp_a.value]}", _box["a"], f"B · {MODE_LABELS[cmp_b.value]}", _box["b"], note, live)

    def _live_a(text, status=""):
        _box["a"] = text
        mo.output.replace(_render(status or "writing version 1 of 2…", 1))

    def _live_b(text, status=""):
        _box["b"] = text
        mo.output.replace(_render(status or "writing version 2 of 2…", 2))

    try:
        _ra, _rb, _seed = compare_pair(
            _engine, _story, premise.value, get_bank(), get_vals(), cfg, cmp_a.value, cmp_b.value, int(n_sent.value), _live_a, _live_b
        )
    except Exception as _e:
        mo.stop(True, error_view("Compare failed", _e))
    mo.stop(_rb is None, mo.callout("Stopped before the second version.", kind="neutral"))
    set_cands(
        {
            "a": _ra["entries"],
            "b": _rb["entries"],
            "mode_a": cmp_a.value,
            "mode_b": cmp_b.value,
            "blind": _blind,
            "swap": _blind and random.random() < 0.5,
            "picked": None,
            "base_len": len(_story),
            "summary_a": _ra["summary"],
            "summary_b": _rb["summary"],
            "seed": _seed,
        }
    )
    shown["compare"] = mo.md("✓ Both versions are ready below.")
    shown["compare"]
    return


@app.cell(hide_code=True)
def _(get_cands, get_story, new_score, score_update, set_cands, set_redo, set_score, set_story, ui_make):
    def _pick(which, _v=None):
        _c = get_cands()
        if not _c or _c.get("picked") is not None:
            return
        if which and len(get_story()) != _c["base_len"]:
            set_cands({**_c, "picked": -1})
            return
        _order = ("b", "a") if _c["swap"] else ("a", "b")
        _key = _order[which - 1] if which in (1, 2) else None
        if _key:
            _chosen = _c[_key]
            set_redo(list(get_story()))
            set_story(lambda s: s + _chosen)
            if _c["blind"]:
                set_score(functools.partial(score_update, cands=_c, chosen_key=_key))
        set_cands({**_c, "picked": which})

    keep1_btn = ui_make(mo.ui.button, label="Keep 1", value=0, on_click=lambda v: v + 1, on_change=functools.partial(_pick, 1), kind="success")
    keep2_btn = ui_make(mo.ui.button, label="Keep 2", value=0, on_click=lambda v: v + 1, on_change=functools.partial(_pick, 2), kind="success")
    neither_btn = ui_make(mo.ui.button, label="Neither", value=0, on_click=lambda v: v + 1, on_change=functools.partial(_pick, 0))
    score_reset_btn = ui_make(mo.ui.button, label="reset tally", value=0, on_click=lambda v: v + 1, on_change=lambda _v: set_score(new_score()))
    return keep1_btn, keep2_btn, neither_btn, score_reset_btn


@app.cell(hide_code=True)
def _(
    MODE_LABELS,
    get_cands,
    get_score,
    keep1_btn,
    keep2_btn,
    neither_btn,
    score_reset_btn,
    score_view,
    story_text,
    two_column_view,
):
    _c = get_cands()
    _tally = score_view(get_score())
    if _c is None:
        _out = mo.vstack([_tally, score_reset_btn]) if _tally is not None else mo.md("")
    else:
        _order = ("b", "a") if _c["swap"] else ("a", "b")
        _shown = _c["picked"] is not None or not _c["blind"]

        def _title(i):
            _k = _order[i - 1]
            return f"Version {i}" + (f" · {MODE_LABELS[_c['mode_' + _k]]}" if _shown else "")

        _cols = two_column_view(_title(1), story_text(_c[_order[0]]), _title(2), story_text(_c[_order[1]]))
        if _c["picked"] is None:
            _act = mo.hstack([keep1_btn, keep2_btn, neither_btn], justify="start")
        elif _c["picked"] == -1:
            _act = mo.callout("The story changed since these were written, so nothing was added. Write both versions again.", kind="warn")
        else:
            _act = mo.md(f"**Kept:** {'version ' + str(_c['picked']) if _c['picked'] else 'neither'}.")
        _out = mo.vstack([_cols, _act] + ([_tally, score_reset_btn] if _tally is not None else []))
    _out
    return


@app.cell(hide_code=True)
def _(ui_make):
    dial_name = ui_make(mo.ui.text, value="", placeholder="e.g. dread", label="Dial name")
    left_word = ui_make(mo.ui.text, value="", placeholder="e.g. safe", label="Left word")
    right_word = ui_make(mo.ui.text, value="", placeholder="e.g. dread", label="Right word")
    left_text = ui_make(mo.ui.text_area, value="", placeholder="LEFT passage: a short scene written the left way (30+ words)", full_width=True)
    right_text = ui_make(mo.ui.text_area, value="", placeholder="RIGHT passage: the same scene written the right way", full_width=True)
    make_btn = ui_make(mo.ui.button, label="🛠 Make dial", value=0, on_click=lambda v: v + 1)
    mix_name = ui_make(mo.ui.text, value="", placeholder="e.g. my noir", label="Mix name")
    mix_btn = ui_make(mo.ui.button, label="🧪 Save the current dial mix as one dial", value=0, on_click=lambda v: v + 1)
    mo.vstack(
        [
            mo.md(
                "## 4 · Make your own dial\n"
                "Fill **two words** (opposites), or **two passages**: the same scene written two ways (the closer the content, the purer the dial). "
                "The model compares its own activations for the two sides; the difference becomes the dial."
            ),
            mo.hstack([dial_name, left_word, right_word, make_btn], justify="start", align="end", wrap=True),
            mo.hstack([left_text, right_text], widths=[1, 1]),
            mo.md("**Mix:** turn several dials, then save that combination as a single new dial (set to the same strength)."),
            mo.hstack([mix_name, mix_btn], justify="start", align="end"),
        ]
    )
    return dial_name, left_text, left_word, make_btn, mix_btn, mix_name, right_text, right_word


@app.cell(hide_code=True)
def _(
    clicks,
    dial_name,
    error_view,
    get_engine,
    left_text,
    left_word,
    make_btn,
    new_click,
    right_text,
    right_word,
    set_bank,
    set_vals,
    shown,
    spec_from_inputs,
):
    mo.stop(not new_click(make_btn, "make", clicks), shown.get("make"))
    _engine = get_engine()
    mo.stop(_engine is None, mo.callout(mo.md("Load a model first."), kind="warn"))
    try:
        _spec = spec_from_inputs(dial_name.value, left_word.value, right_word.value, left_text.value, right_text.value)
    except ValueError as _e:
        mo.stop(True, mo.callout(str(_e), kind="warn"))
    try:
        with mo.status.spinner(title=f"Building dial “{_spec['name']}” from the model's activations…"):
            _info = _engine.build_dial(_spec)
    except Exception as _e:
        mo.stop(True, error_view("Building the dial failed", _e))
    set_bank(lambda b: [d for d in b if d["name"] != _spec["name"]] + [_spec])
    set_vals(lambda v: {**v, _spec["name"]: 0.0})
    _sep = _info.get("sep")
    shown["make"] = mo.callout(
        mo.md(
            f"Dial **{_spec['name']}** ({_spec['left']} ↔ {_spec['right']}) is in the sidebar."
            + (f" Contrast measured: {_sep:.2f}." if isinstance(_sep, float) else "")
        ),
        kind="success",
    )
    shown["make"]
    return


@app.cell(hide_code=True)
def _(
    clicks,
    error_view,
    get_bank,
    get_engine,
    get_pins,
    get_vals,
    mix_btn,
    mix_name,
    mix_spec,
    new_click,
    nonzero,
    set_bank,
    set_vals,
    shown,
    slider_value,
):
    mo.stop(not new_click(mix_btn, "mix", clicks), shown.get("mix"))
    _engine = get_engine()
    mo.stop(_engine is None, mo.callout(mo.md("Load a model first."), kind="warn"))
    _active = nonzero(get_vals())
    mo.stop(len(_active) < 2, mo.callout("Turn at least two dials first; the mix saves their combination.", kind="warn"))
    _spec = mix_spec(mix_name.value, _active, get_bank())
    try:
        _info = _engine.build_dial(_spec)
    except Exception as _e:
        mo.stop(True, error_view("Mixing failed", _e))
    _pins = set(get_pins())
    _level = slider_value(_info.get("scale") or 1.0)
    set_bank(lambda b: [d for d in b if d["name"] != _spec["name"]] + [_spec])
    set_vals(lambda v: {**{k: (0.0 if (k in _active and k not in _pins) else x) for k, x in v.items()}, _spec["name"]: _level})
    shown["mix"] = mo.callout(
        mo.md(f"Saved **{_spec['name']}** = {', '.join(f'{k} {v:+.2f}' for k, v in _active.items())}. It is set to {_level:+.2f}; the parts were set to 0 (pinned ones kept)."),
        kind="success",
    )
    shown["mix"]
    return


@app.cell(hide_code=True)
def _(ui_make):
    n_props = ui_make(mo.ui.slider, start=2, stop=6, step=1, value=4, label="how many", show_value=True)
    suggest_btn = ui_make(mo.ui.button, label="💡 Suggest dials from the story", value=0, on_click=lambda v: v + 1)
    mo.vstack(
        [
            mo.md("## 5 · Dials proposed from the story\nThe model reads the story so far and proposes pairs of opposites that fit it. Tick the ones you want and make them."),
            mo.hstack([n_props, suggest_btn], justify="start", align="center"),
        ]
    )
    return n_props, suggest_btn


@app.cell(hide_code=True)
def _(
    clicks,
    error_view,
    get_engine,
    get_story,
    n_props,
    new_click,
    premise,
    propose_dials,
    set_props,
    shown,
    suggest_btn,
):
    mo.stop(not new_click(suggest_btn, "suggest", clicks), shown.get("suggest"))
    _engine = get_engine()
    mo.stop(_engine is None, mo.callout(mo.md("Load a model first."), kind="warn"))
    try:
        with mo.status.spinner(title="Reading the story…"):
            _props, _raw = propose_dials(_engine, get_story(), premise.value, int(n_props.value))
    except ValueError as _e:
        mo.stop(True, mo.callout(str(_e), kind="warn"))
    except Exception as _e:
        mo.stop(True, error_view("Suggesting failed", _e))
    set_props(_props)
    shown["suggest"] = mo.md(f"✓ {len(_props)} suggestion(s) below." if _props else "The model's answer could not be read as dials; try again.")
    shown["suggest"]
    return


@app.cell(hide_code=True)
def _(get_props, ui_make):
    prop_make_btn = ui_make(mo.ui.button, label="🛠 Make the ticked dials", value=0, on_click=lambda v: v + 1)
    _props = get_props()
    prop_pick = mo.ui.array(
        [mo.ui.checkbox(value=True, label=f"**{p['left']} ↔ {p['right']}** · {p.get('why', '')}") for p in _props]
    )
    mo.vstack([prop_pick[i] for i in range(len(_props))] + [prop_make_btn]) if _props else mo.md("")
    return (prop_make_btn, prop_pick)


@app.cell(hide_code=True)
def _(
    clicks,
    error_view,
    get_engine,
    get_props,
    new_click,
    prop_make_btn,
    prop_pick,
    set_bank,
    set_props,
    set_vals,
    shown,
    words_spec,
):
    mo.stop(not new_click(prop_make_btn, "propmake", clicks), shown.get("propmake"))
    _engine = get_engine()
    mo.stop(_engine is None, mo.callout(mo.md("Load a model first."), kind="warn"))
    _chosen = [p for p, on in zip(get_props(), prop_pick.value) if on]
    mo.stop(not _chosen, mo.callout("Nothing ticked.", kind="warn"))
    _made = []
    try:
        for _p in _chosen:
            _spec = words_spec("", _p["left"], _p["right"])
            with mo.status.spinner(title=f"Building “{_spec['name']}”…"):
                _engine.build_dial(_spec)
            _made.append(_spec)
    except Exception as _e:
        mo.stop(True, error_view("Building a dial failed", _e))
    _names = {s["name"] for s in _made}
    set_bank(lambda b: [d for d in b if d["name"] not in _names] + _made)
    set_vals(lambda v: {**v, **{n: 0.0 for n in _names}})
    set_props([])
    shown["propmake"] = mo.callout(mo.md("New dials in the sidebar: " + ", ".join(f"**{n}**" for n in _names)), kind="success")
    shown["propmake"]
    return


@app.cell(hide_code=True)
def _(get_bank, ui_make):
    cal_btn = ui_make(mo.ui.button, label="📏 Calibrate strength", value=0, on_click=lambda v: v + 1)
    _names = [d["name"] for d in get_bank()]
    cal_dd = ui_make(mo.ui.dropdown, options=_names, value="tension" if "tension" in _names else (_names[0] if _names else None), label="Dial to test")
    mo.vstack(
        [
            mo.md(
                "## 6 · Calibrate\n"
                "Writes the same next sentences at several strengths of one dial (same seed), measures readability with the plain model, "
                "and sets **Overall strength** so that the slider's full range stays readable. Run it once per model."
            ),
            mo.hstack([cal_dd, cal_btn], justify="start", align="end"),
        ]
    )
    return (cal_btn, cal_dd)


@app.cell(hide_code=True)
def _(
    cal_btn,
    cal_dd,
    calibrate_dial,
    calibration_view,
    cfg,
    clicks,
    error_view,
    get_bank,
    get_engine,
    get_gain,
    get_story,
    new_click,
    premise,
    set_gain,
    shown,
):
    mo.stop(not new_click(cal_btn, "cal", clicks), shown.get("cal"))
    _engine = get_engine()
    mo.stop(_engine is None, mo.callout(mo.md("Load a model first."), kind="warn"))
    _rows = []

    def _row(r):
        _rows.append(r)
        mo.output.replace(calibration_view(_rows, None, cal_dd.value, None))

    try:
        _res = calibrate_dial(_engine, get_story(), premise.value, get_bank(), cfg, cal_dd.value, on_row=_row)
    except Exception as _e:
        mo.stop(True, error_view("Calibration failed", _e))
    _before = get_gain()
    set_gain(_res["suggest"])
    shown["cal"] = calibration_view(_res["rows"], _res, cal_dd.value, _before)
    shown["cal"]
    return


@app.cell(hide_code=True)
def _(
    cfg,
    export_dials_json,
    export_presets_json,
    export_story_json,
    export_story_md,
    get_bank,
    get_engine,
    get_pins,
    get_presets,
    get_story,
    get_vals,
    premise,
):
    _engine = get_engine()
    _story = get_story()
    _model = _engine.model_id if _engine is not None else None
    _md = export_story_md(_story, premise.value)
    _js = export_story_json(_story, premise.value, get_bank(), get_vals(), get_pins(), get_presets(), _model, cfg)
    mo.vstack(
        [
            mo.md("## 7 · Export & import"),
            mo.hstack(
                [
                    mo.download(data=_md.encode("utf-8"), filename="story.md", mimetype="text/markdown", label="Story (.md)"),
                    mo.download(data=_js.encode("utf-8"), filename="steer-studio-session.json", mimetype="application/json", label="Story + dials + settings (.json)"),
                    mo.download(data=export_dials_json(get_bank()).encode("utf-8"), filename="steer-studio-dials.json", mimetype="application/json", label="My dials (.json)"),
                    mo.download(data=export_presets_json(get_presets()).encode("utf-8"), filename="steer-studio-presets.json", mimetype="application/json", label="Presets (.json)"),
                ],
                justify="start",
                wrap=True,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ui_make):
    import_file = ui_make(mo.ui.file, filetypes=[".json"], kind="button", label="Choose a Steer Studio .json")
    import_btn = ui_make(mo.ui.button, label="Apply import", value=0, on_click=lambda v: v + 1)
    mo.hstack([import_file, import_btn], justify="start", align="center")
    return import_btn, import_file


@app.cell(hide_code=True)
def _(
    BUILTIN_NAMES,
    clicks,
    error_view,
    get_bank,
    get_engine,
    import_btn,
    import_file,
    new_click,
    parse_import,
    set_bank,
    set_pins,
    set_presets,
    set_story,
    set_vals,
    shown,
):
    mo.stop(not new_click(import_btn, "import", clicks), shown.get("import"))
    _raw = import_file.contents() if import_file.value else None
    mo.stop(not _raw, mo.callout("Choose a file first.", kind="warn"))
    try:
        _imp = parse_import(_raw.decode("utf-8"))
    except Exception as _e:
        mo.stop(True, error_view("This file could not be read", _e))
    _engine = get_engine()
    _have = {d["name"] for d in get_bank()}
    _custom = [d for d in _imp["dials"] if d["name"] not in BUILTIN_NAMES]
    try:
        if _engine is not None:
            for _d in _custom:
                _engine.build_dial(_d)
    except Exception as _e:
        mo.stop(True, error_view("Rebuilding an imported dial failed", _e))
    _done = []
    if _custom:
        _cn = {d["name"] for d in _custom}
        set_bank(lambda b: [d for d in b if d["name"] not in _cn] + _custom)
        _done.append(f"{len(_custom)} dial(s)")
    if _imp["kind"] == "session":
        set_story(_imp["story"])
        set_vals(lambda v: {**{k: 0.0 for k in v}, **{k: 0.0 for k in _have | {d['name'] for d in _custom}}, **_imp["values"]})
        set_pins(_imp["pins"])
        _done.append(f"story ({len(_imp['story'])} sentences), dial settings")
    if _imp["presets"]:
        set_presets(lambda ps: {**ps, **_imp["presets"]})
        _done.append(f"{len(_imp['presets'])} preset(s)")
    _tail = "" if (_engine is not None or not _custom) else " Custom dials are built when you load a model."
    shown["import"] = mo.callout(mo.md("Imported: " + (", ".join(_done) or "nothing new") + "." + _tail), kind="success")
    shown["import"]
    return


@app.cell(hide_code=True)
def _(ui_make):
    band_ui = ui_make(
        mo.ui.range_slider, start=0.0, stop=1.0, step=0.05, value=[0.30, 0.65], label="steered layers (share of the model's depth)", show_value=True, full_width=True
    )
    push_ui = ui_make(
        mo.ui.slider, start=0.1, stop=2.0, step=0.05, value=0.5, label="push at dial 1.0 (share of the activation size, spread over those layers)", show_value=True, full_width=True
    )
    cap_ui = ui_make(mo.ui.slider, start=1.0, stop=8.0, step=0.25, value=4.0, label="maximum total push, in dial units", show_value=True, full_width=True)
    keep_ui = ui_make(mo.ui.switch, value=True, label="keep activation size (turn, don't inflate)")
    top_p_ui = ui_make(mo.ui.slider, start=0.5, stop=1.0, step=0.01, value=0.92, label="top-p", show_value=True)
    seed_ui = ui_make(mo.ui.number, start=0, stop=2147483647, step=1, value=0, label="seed (0 = new each press)")
    numbers_ui = ui_make(mo.ui.switch, value=True, label="show sentence numbers")
    mo.accordion(
        {
            "⚙ Advanced settings": mo.vstack(
                [band_ui, push_ui, cap_ui, keep_ui, mo.hstack([top_p_ui, seed_ui, numbers_ui], justify="start", wrap=True)]
            )
        }
    )
    return band_ui, cap_ui, keep_ui, numbers_ui, push_ui, seed_ui, top_p_ui


@app.cell(hide_code=True)
def _(
    band_ui,
    cap_ui,
    gain_ui,
    guard_thr,
    guard_ui,
    keep_ui,
    numbers_ui,
    push_ui,
    seed_ui,
    temp_ui,
    top_p_ui,
    view_sw,
):
    cfg = {
        "gain": float(gain_ui.value),
        "guard": bool(guard_ui.value),
        "guard_threshold": float(guard_thr.value),
        "band_lo": float(band_ui.value[0]),
        "band_hi": float(band_ui.value[1]),
        "push": float(push_ui.value),
        "cap": float(cap_ui.value),
        "keep_scale": bool(keep_ui.value),
        "top_p": float(top_p_ui.value),
        "seed": int(seed_ui.value or 0),
        "numbers": bool(numbers_ui.value),
        "temperature": float(temp_ui.value),
        "spaceship": bool(view_sw.value),
    }
    return (cfg,)


@app.cell(hide_code=True)
def _(auto_sw, clicks, get_engine, set_auto):
    # Start the model by itself once per session when the switch is on (after everything else has run).
    if auto_sw.value and get_engine() is None and not clicks.get("auto_fired"):
        clicks["auto_fired"] = True
        set_auto(lambda n: n + 1)
    return


@app.cell(hide_code=True)
def _(
    STUDIO_VERSION,
    compare_pair,
    export_story_json,
    is_interrupt,
    mix_spec,
    parse_import,
    passages_spec,
    propose_dials,
    read_sentences,
    words_spec,
    write_passage,
):
    CHECK_PREMISE = "A night-shift nurse hears her own name called from an empty ward."
    CHECK_CALM = (
        "The kitchen was warm and bright. Mum hummed while the kettle boiled, the dog snored by the door, "
        "and someone had left a plate of biscuits on the table for whoever came in first."
    )
    CHECK_TENSE = (
        "The corridor went on too long. Every door was shut, every light buzzed, and somewhere behind her "
        "the footsteps stopped exactly when she stopped, as if they had been waiting for her to notice."
    )
    CHECK_STEPS = [
        "write · real steering, dial pushed up",
        "write · same seed, dial pushed down",
        "margin readings follow the dial",
        "compare · steered vs plain, same seed",
        "write · instruction only",
        "write · steering + instruction",
        "time knob · keep 1 sentence, write again",
        "own dial · two words",
        "own dial · two passages",
        "mix · two dials as one",
        "dials proposed from the story",
        "export → import",
    ]

    def gpu_numbers():
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                return {
                    "used_gb": round((total - free) / 1e9, 1),
                    "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                    "total_gb": round(total / 1e9, 1),
                }
        except Exception:
            pass
        return {}

    def kernel_flags():
        import importlib.util

        return {m: importlib.util.find_spec(m) is not None for m in ("fla", "causal_conv1d")}

    def run_checks(engine, bank, cfg, env=None, on_row=None):
        """One press: try every part of the studio on the loaded model with a scratch story.
        Nothing here touches the person's story, dials, presets or settings."""
        c = {**cfg, "seed": 1234}
        names = [n for n in (d["name"] for d in bank) if n in engine.units and not str(n).startswith("check-")]
        dial = "tension" if "tension" in names else (names[0] if names else None)
        other = next((n for n in ("humour", "mood", "pace") if n in names and n != dial), next((n for n in names if n != dial), None))
        rows, made, keep = [], [], {}
        t_all = time.time()

        def text_of(entries):
            return "".join(e["text"] for e in entries).strip()

        def step(name, fn):
            if on_row:
                on_row(rows, name)
            t0 = time.time()
            row = {"step": name, "ok": False, "s": 0.0, "info": ""}
            try:
                ok, info = fn()
                row.update(ok=bool(ok), info=str(info))
            except BaseException as e:
                if is_interrupt(e):
                    raise
                row.update(ok=False, info=f"{type(e).__name__}: {str(e)[:300]}")
            row["s"] = round(time.time() - t0, 1)
            rows.append(row)
            return row

        def write(story, vals, mode, n, cfg_=None):
            r = write_passage(engine, story, CHECK_PREMISE, bank + made, vals, cfg_ or c, mode, n)
            if r["interrupted"]:
                raise KeyboardInterrupt("stopped")
            return r

        def s_up():
            r = write([], {dial: 1.5}, "real", 3)
            res = r["attempts"][-1]["res"]
            g = r["entries"][0]["guard"] if r["entries"] else {}
            keep["up"], keep["tps"] = r["entries"], round(res["tokens"] / max(res["seconds"], 1e-6), 1)
            return bool(r["entries"]), (
                f"{dial} +1.5 · {len(r['entries'])} sentences · {res['tokens']} tokens · {keep['tps']} tokens/s"
                f" · guard {g.get('nll')} at {int(100 * (g.get('mult') or 1))} %"
            )

        def s_down():
            r = write([], {dial: -1.5}, "real", 3)
            keep["down"] = r["entries"]
            return bool(r["entries"]) and text_of(r["entries"]) != text_of(keep.get("up", [])), f"{dial} −1.5 · {len(r['entries'])} sentences · differs from +1.5"

        def s_read():
            def mean_of(entries):
                reads = read_sentences(engine, entries, CHECK_PREMISE, bank, c)
                vals = [r.get(dial) for r in reads if r.get(dial) is not None]
                return sum(vals) / len(vals) if vals else None

            up, down = mean_of(keep["up"]), mean_of(keep["down"])
            keep["read_up"], keep["read_down"] = up, down
            if up is None or down is None:
                return False, "no readings came back"
            return up > down, f"{dial} reads {up:+.2f} when pushed up, {down:+.2f} when pushed down"

        def s_compare():
            ra, rb, seed = compare_pair(engine, [], CHECK_PREMISE, bank, {dial: 1.5}, c, "real", "off", 2)
            ta, tb = text_of(ra["entries"]), text_of((rb or {}).get("entries", []))
            keep["plain"] = tb
            na, nb = ra["entries"][0]["guard"].get("nll") if ra["entries"] else None, (rb["entries"][0]["guard"].get("nll") if rb and rb["entries"] else None)
            return bool(ta and tb and ta != tb), f"seed {seed} · steered and plain differ · readability {na} vs {nb}"

        def s_mode(mode):
            def f():
                r = write([], {dial: 1.5}, mode, 1)
                return bool(r["entries"]), f"{len(r['entries'])} sentence · {text_of(r['entries'])[:60]}…"

            return f

        def s_knob():
            story = list(keep["up"])
            if len(story) < 2:
                return False, "the first passage had fewer than 2 sentences"
            r = write(story[:1], {dial: 1.5}, "real", 2, {**c, "seed": 4321})
            new = story[:1] + r["entries"]
            same_start = new[0]["text"] == story[0]["text"]
            changed = text_of(new[1:]) != text_of(story[1:])
            return same_start and bool(r["entries"]), f"kept sentence 1 · {len(r['entries'])} new · future changed: {'yes' if changed else 'no'}"

        def s_words():
            spec = words_spec("check-words", "cheerful", "gloomy")
            info = engine.build_dial(spec)
            made.append(spec)
            r = write([], {spec["name"]: 1.5}, "real", 1)
            return bool(r["entries"]) and spec["name"] in engine.units, f"cheerful ↔ gloomy · separation {info.get('sep')} · wrote {len(r['entries'])} sentence"

        def s_passages():
            spec = passages_spec("check-passages", CHECK_CALM, CHECK_TENSE)
            info = engine.build_dial(spec)
            made.append(spec)
            r = write([], {spec["name"]: 1.5}, "real", 1)
            return bool(r["entries"]) and spec["name"] in engine.units, f"calm kitchen ↔ tense corridor · separation {info.get('sep')} · wrote {len(r['entries'])} sentence"

        def s_mix():
            if not other:
                return False, "needs two dials"
            spec = mix_spec("check-mix", {dial: 1.0, other: 0.5}, bank)
            info = engine.build_dial(spec)
            made.append(spec)
            return spec["name"] in engine.units, f"{dial} + ½ {other} · scale {info.get('scale')}"

        def s_propose():
            src = keep.get("up") or [{"text": CHECK_TENSE}]
            props, raw = propose_dials(engine, src, CHECK_PREMISE, 3)
            pairs = ", ".join(f"{p['left']} ↔ {p['right']}" for p in props)
            return bool(props), (pairs or f"could not read the answer: {raw[:120]!r}")

        def s_export():
            story = keep.get("up") or []
            js = export_story_json(story, CHECK_PREMISE, bank + made, {dial: 1.5}, [dial], {"check preset": {dial: 1.0}}, engine.model_id, c)
            back = parse_import(js)
            same_story = [e["text"] for e in back["story"]] == [e["text"] for e in story]
            same_dials = sorted(d["name"] for d in back["dials"]) == sorted(d["name"] for d in bank + made if d.get("kind") != "builtin")
            ok = same_story and same_dials and "check preset" in back["presets"]
            return ok, f"{len(js) // 1024 + 1} KB · {len(back['story'])} sentences, {len(back['dials'])} own dials, presets back"

        plan = [s_up, s_down, s_read, s_compare, s_mode("instruction"), s_mode("both"), s_knob, s_words, s_passages, s_mix, s_propose, s_export]
        try:
            if dial is None:
                rows.append({"step": "dials", "ok": False, "s": 0.0, "info": "no dials are built on this model"})
            else:
                for name, fn in zip(CHECK_STEPS, plan):
                    step(name, fn)
        finally:
            for spec in made:
                for store in (engine.units, getattr(engine, "sep", {}), getattr(engine, "half", {})):
                    store.pop(spec["name"], None)
        e = env or {}
        report = {
            "format": "steer-studio.check.v1",
            "version": STUDIO_VERSION,
            "when": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": engine.model_id,
            "engine": engine.kind,
            "passed": sum(1 for r in rows if r["ok"]),
            "total": len(rows),
            "seconds": round(time.time() - t_all, 1),
            "tokens_per_s": keep.get("tps"),
            "readings": {"up": keep.get("read_up"), "down": keep.get("read_down")},
            "env": {k: e.get(k) for k in ("gpu", "gpu_mem_gb", "cc", "torch", "transformers")},
            "start": dict(engine.stats),
            "gpu": gpu_numbers(),
            "kernels": kernel_flags(),
            "settings": {k: c.get(k) for k in ("gain", "guard_threshold", "band_lo", "band_hi", "push", "cap", "keep_scale", "temperature", "top_p")},
            "steps": rows,
            "samples": {"up": text_of(keep.get("up", []))[:240], "down": text_of(keep.get("down", []))[:240], "plain": (keep.get("plain") or "")[:240]},
        }
        return report

    def checks_view(rows, report=None, running=None):
        trs = []
        for r in rows:
            mark = "✅" if r["ok"] else "❌"
            trs.append(
                f"<tr><td style='padding:3px 8px'>{mark}</td><td style='padding:3px 8px;white-space:nowrap'>{html.escape(r['step'])}</td>"
                f"<td style='padding:3px 8px;color:#888;white-space:nowrap'>{r['s']:.1f} s</td><td style='padding:3px 8px'>{html.escape(r['info'])}</td></tr>"
            )
        if running:
            trs.append(f"<tr><td style='padding:3px 8px'>⏳</td><td style='padding:3px 8px' colspan=3>{html.escape(running)}…</td></tr>")
            done = len(rows)
            trs.extend(
                f"<tr><td style='padding:3px 8px;color:#aaa'>·</td><td style='padding:3px 8px;color:#aaa' colspan=3>{html.escape(s)}</td></tr>"
                for s in CHECK_STEPS[done + 1 :]
            )
        table = mo.Html(f"<table style='font-size:.85rem;border-collapse:collapse'>{''.join(trs)}</table>")
        if report is None:
            return table
        js = json.dumps(report, ensure_ascii=False, indent=1)
        good = report["passed"] == report["total"]
        head = mo.callout(
            mo.md(
                f"**{report['passed']} of {report['total']} passed** in {report['seconds']:.0f} s · "
                f"{report.get('tokens_per_s') or '–'} tokens/s · version {html.escape(report['version'])}. "
                "Send the report to Claude: download it below and drop the file into the chat, "
                "or open *report text* and copy it."
            ),
            kind="success" if good else "warn",
        )
        return mo.vstack(
            [
                head,
                table,
                mo.download(data=js.encode("utf-8"), filename="steer-studio-check.json", mimetype="application/json", label="⬇ Report (.json)"),
                mo.Html(
                    "<details><summary>report text</summary>"
                    f"<pre style='white-space:pre-wrap;font-size:.72rem;max-height:24rem;overflow:auto'>{html.escape(js)}</pre></details>"
                ),
            ]
        )
    return (
        CHECK_CALM,
        CHECK_PREMISE,
        CHECK_STEPS,
        CHECK_TENSE,
        checks_view,
        gpu_numbers,
        kernel_flags,
        run_checks,
    )


@app.cell(hide_code=True)
def _(STUDIO_VERSION, ui_make):
    check_btn = ui_make(mo.ui.button, label="🩺 Check this copy", value=0, on_click=lambda v: v + 1)
    mo.accordion(
        {
            "🩺 Check this copy (for troubleshooting)": mo.vstack(
                [
                    mo.md(
                        "One press tries every part of the studio on the loaded model with a scratch story: writing up and down, "
                        "the margin readings, compare, instruction modes, the time knob, both kinds of own dial, a mix, "
                        "suggestions and export/import. About 2 minutes with the 27B. Your story, dials and settings are not touched. "
                        f"Version: *{STUDIO_VERSION}*."
                    ),
                    check_btn,
                ]
            )
        }
    )
    return (check_btn,)


@app.cell(hide_code=True)
def _(check_btn, checks_view, cfg, clicks, env, error_view, get_bank, get_engine, new_click, run_checks, shown):
    mo.stop(not new_click(check_btn, "check", clicks), shown.get("check"))
    _engine = get_engine()
    mo.stop(_engine is None, mo.callout(mo.md("Start the model first (section 1), then press 🩺 again."), kind="warn"))
    try:
        _rep = run_checks(_engine, list(get_bank()), cfg, env, on_row=lambda rows, nxt: mo.output.replace(checks_view(rows, None, nxt)))
    except Exception as _e:
        mo.stop(True, error_view("The check stopped", _e))
    shown["check"] = checks_view(_rep["steps"], _rep)
    shown["check"]
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---
    ### How it works
    * **Dials are directions inside the model.** For each dial the model reads the same story fragments twice, once asked to write one way (e.g. *calm*) and once the other way (*tense*). The average difference of its activations, layer by layer, is the dial's direction.
    * **Real steering** adds those directions to the model's activations in the middle layers while it writes, scaled to the size of the activations there. Nothing about the dial appears in the prompt. **Instruction only** puts the same wishes into the prompt instead, so you can compare the two.
    * **Coherence guard:** the push is capped, the activation size can be kept (the push turns the activations rather than inflating them), and after each passage the plain model scores how readable it is. If the passage is unreadable or repeats itself, the steering is eased to 60 %, then 35 %, and the passage is written again.
    * **Credits:** inspired by [Spaceship IDE](https://github.com/chuanqisun/spaceship) by Chuanqi Sun (MIT) and [steer](https://github.com/harishkotra/steer) by Harish Kotra (MIT). Independent implementation. Model: [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-27B) (Apache 2.0).
    """)
    return


@app.cell(hide_code=True)
def _():
    def ui_make(ctor, *args, **kw):
        """Build a marimo UI element; drop cosmetic options an older marimo does not know."""
        optional = ["rows", "inline", "full_width", "debounce", "show_value", "kind", "wrap"]
        while True:
            try:
                return ctor(*args, **kw)
            except TypeError as e:
                bad = next((k for k in optional if k in kw and k in str(e)), None)
                if bad is None:
                    bad = next((k for k in optional if k in kw), None)
                if bad is None:
                    raise
                kw.pop(bad)

    def new_click(button, key, store):
        """True once per click: actions run only when the button's click count goes up,
        never because some other input made their cell run again."""
        n = int(button.value or 0)
        prev_button, prev_n = store.get(key, (None, 0))
        if prev_button is not button:  # the button was rebuilt: its count restarted at 0
            prev_n = 0
        store[key] = (button, max(n, prev_n))
        return n > prev_n

    def slider_value(v, lo=-2.0, hi=2.0, step=0.05):
        v = min(max(float(v or 0.0), lo), hi)
        return round(round(v / step) * step, 2)

    STUDIO_VERSION = "2026-12-06 · check"

    MODEL_CHOICES = {
        "Qwen3.5-27B · best writing · ready in about 3 min": "Qwen/Qwen3.5-27B",
        "Qwen3.5-9B · faster writing · ready in about 1 min": "Qwen/Qwen3.5-9B",
        "Qwen3.5-4B · quickest, simpler writing · under 1 min": "Qwen/Qwen3.5-4B",
        "Qwen3.5-27B FP8 · smaller download (not tested yet)": "Qwen/Qwen3.5-27B-FP8",
        "Practice mode · no model, canned text (no GPU needed)": "practice",
    }
    MODE_LABELS = {"real": "real steering", "instruction": "instruction only", "both": "steering + instruction", "off": "plain model"}

    WRITER_SYSTEM = (
        "You are a gifted fiction writer working on a story with a partner. "
        "Continue the story exactly where it stops, in the same language. "
        "Write only story text: no titles, no notes, no questions, no commentary."
    )
    PROPOSE_SYSTEM = "You are a sharp fiction editor."
    PROPOSE_PROMPT = (
        "Here is a story in progress.\n\nPremise: {premise}\n\nStory so far:\n\"\"\"\n{story}\n\"\"\"\n\n"
        "Suggest {n} \"dials\" a writer could turn to change how the NEXT part of THIS story feels. "
        "Each dial is a pair of opposite words (one or two words each), for example: calm / tense, innocent / sinister, hopeful / doomed. "
        "Pick dials that fit this particular story, not generic ones.\n"
        "Answer with JSON only, no other text:\n"
        "[{{\"left\": \"...\", \"right\": \"...\", \"why\": \"one short reason\"}}]"
    )

    def builtin_dials():
        def d(name, left, right, ld, rd):
            return {"name": name, "left": left, "right": right, "left_desc": ld, "right_desc": rd, "kind": "builtin"}

        return [
            d("tone", "cold", "warm", "cold, detached and clinical", "warm, tender and affectionate"),
            d("tension", "calm", "tense", "calm and relaxed, with nothing at stake", "tense and suspenseful, full of dread and high stakes"),
            d("pace", "slow", "fast", "slow and lingering, dwelling on every moment", "fast and urgent, rushing from one event to the next"),
            d("surprise", "expected", "surprising", "predictable and conventional, everything happens as expected", "surprising and unpredictable, with sudden unexpected turns"),
            d("mood", "gloomy", "joyful", "melancholy, sad and gloomy", "joyful, bright and cheerful"),
            d(
                "point of view",
                "distant",
                "intimate",
                "told by a distant outside narrator who never enters anyone's head",
                "told from deep inside the character's head, with their private thoughts and feelings",
            ),
            d("formality", "casual", "formal", "casual and colloquial, like talking to a friend", "formal, elevated and literary, with refined vocabulary"),
            d("vividness", "plain", "vivid", "plain and sparse, just the bare facts with no description", "vivid and sensory, rich with sights, sounds, smells and textures"),
            d("humour", "serious", "funny", "completely serious and earnest", "funny, witty and playful, full of comic touches"),
            d("darkness", "light", "dark", "light, gentle and innocent", "dark, grim and disturbing"),
            d("sentence length", "short", "long", "written in very short, clipped, punchy sentences", "written in long, flowing sentences with many clauses"),
        ]

    BUILTIN_NAMES = [x["name"] for x in builtin_dials()]
    BUILTIN_PRESETS = {
        "Neutral": {},
        "Noir": {"darkness": 0.8, "tension": 0.6, "vividness": 0.5, "sentence length": -0.6, "tone": -0.4},
        "Fairy tale": {"tone": 0.8, "darkness": -0.6, "vividness": 0.7, "formality": 0.4, "surprise": 0.3},
        "Thriller": {"tension": 1.0, "pace": 0.9, "sentence length": -0.7, "surprise": 0.6},
        "Cosy": {"tone": 0.9, "tension": -0.8, "mood": 0.6, "pace": -0.4},
        "Comic": {"humour": 1.0, "formality": -0.6, "mood": 0.6, "surprise": 0.5},
        "Literary": {"formality": 0.7, "vividness": 0.6, "sentence length": 0.7, "point of view": 0.5, "pace": -0.5},
    }

    FRAGMENT_BASE = (
        "The door opened and she stepped into the room.",
        "He picked up the letter that was lying on the kitchen table.",
        "The train pulled into the station a little after noon.",
        "They walked along the road until they reached the old bridge.",
        "Morning came, and the town slowly woke up.",
        "She looked at the photograph for a long time before she spoke.",
        "The boy climbed the hill behind the house.",
        "Rain had been falling since the early afternoon.",
        "At the end of the corridor there was a small window.",
        "The phone rang twice and then stopped.",
        "My brother and I had not spoken in three years.",
        "The market was already busy when we arrived.",
        "He counted the coins in his hand again.",
        "The ship left the harbour as the sun went down.",
        "Nobody noticed when the old man sat down on the bench.",
        "I found the key under a stone by the garden gate.",
    )

    def fragments():
        out = []
        for s in FRAGMENT_BASE:
            w = s.split()
            out.append(" ".join(w[: max(3, len(w) // 2)]))
            out.append(s)
        return out

    def is_interrupt(e):
        return isinstance(e, KeyboardInterrupt) or "Interrupt" in type(e).__name__

    THINK_TAGS = re.compile(r"</?think>")

    def clean_generated(text):
        text = THINK_TAGS.sub("", text or "")
        for junk in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
            text = text.replace(junk, "")
        return text

    TERMINATORS = ".!?…؟"
    CJK_TERMINATORS = "。！？"
    CLOSERS = "\"'”’»)]"
    OPENERS = "\"'“‘«(["
    ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "mt", "vs", "etc", "e.g", "i.e", "no", "fig"}

    def sentence_ends(text, final=False):
        """Indexes just after each complete sentence. A sentence is complete when its
        terminator is followed by a new sentence (capital or caseless letter, digit, quote)
        or a line break; with final=True the end of the text also counts."""
        ends = []
        i, n = 0, len(text)
        while i < n:
            ch = text[i]
            if ch in CJK_TERMINATORS:
                j = i + 1
                while j < n and text[j] in CLOSERS + "」』":
                    j += 1
                ends.append(j)
                i = j
                continue
            if ch not in TERMINATORS:
                i += 1
                continue
            j = i
            while j < n and text[j] in TERMINATORS:
                j += 1
            while j < n and text[j] in CLOSERS:
                j += 1
            if ch == ".":
                m = re.search(r"(\w[\w.]*)$", text[:i])
                word = m.group(1).lower() if m else ""
                if word in ABBREVIATIONS or (len(word) == 1 and word.isalpha() and word.upper() == text[i - 1]):
                    i = j
                    continue
            rest = text[j:]
            if not rest:
                if final:
                    ends.append(j)
                break
            if rest[0] == "\n":
                ends.append(j)
            else:
                m = re.match(r"[ \t]+(.)", rest)
                if m:
                    c = m.group(1)
                    if c in OPENERS or c.isdigit() or (c.isalpha() and (c.isupper() or c.lower() == c.upper())):
                        ends.append(j)
            i = j
        return ends

    def split_complete(text, finished=False):
        """Split generated text into complete sentences (whitespace kept on the next one) and the unfinished tail."""
        ends = sentence_ends(text, final=finished)
        pieces, s = [], 0
        for e in ends:
            if text[s:e].strip():
                pieces.append(text[s:e])
            elif pieces:
                pieces[-1] += text[s:e]
            s = e
        tail = text[s:]
        if finished and re.search(r"\w", tail):
            pieces.append(tail)
            tail = ""
        return pieces, tail

    def join_continuation(so_far, new):
        if new and so_far and not so_far[-1].isspace() and not new[0].isspace():
            return " " + new
        return new

    def story_text(story):
        return "".join(e["text"] for e in story)

    def nonzero(vals):
        return {k: round(float(v), 2) for k, v in (vals or {}).items() if abs(float(v)) >= 0.01}

    def make_entry(text, by, mode="", vals=None, gain=None, guard=None):
        return {"text": text, "by": by, "mode": mode, "vals": dict(vals or {}), "gain": gain, "guard": guard}

    def user_entries(text, story):
        text = (text or "").rstrip()
        if not text.strip():
            return []
        text = join_continuation(story_text(story), text)
        pieces, tail = split_complete(text, finished=True)
        return [make_entry(p, "you") for p in pieces + ([tail] if tail.strip() else [])]

    def short(text, n=60):
        t = " ".join((text or "").split())
        return t if len(t) <= n else t[: n - 1] + "…"

    def entry_summary(i, e):
        if e.get("by") == "you":
            return f"#{i} · written by you"
        bits = [f"#{i}", MODE_LABELS.get(e.get("mode"), e.get("mode") or "")]
        if e.get("vals") and e.get("mode") != "off":
            bits.append(", ".join(f"{k} {v:+.2f}" for k, v in e["vals"].items()))
        if e.get("gain") is not None and e.get("mode") in ("real", "both"):
            bits.append(f"strength {e['gain']:.2f}")
        g = e.get("guard") or {}
        if g.get("on"):
            s = "guard " + (f"{g['nll']:.2f}" if g.get("nll") is not None else "–")
            s += " ⚠ " + "; ".join(g.get("reasons") or []) if g.get("warn") else " ✓"
            if g.get("mult", 1.0) < 1.0:
                s += f" (eased to {int(g['mult'] * 100)} %)"
            bits.append(s)
        return " · ".join(b for b in bits if b)

    def magnitude_word(v):
        a = abs(float(v))
        if a < 0.15:
            return None
        if a < 0.45:
            return "slightly"
        if a < 0.9:
            return "clearly"
        if a < 1.4:
            return "strongly"
        return "extremely"

    def style_instruction(vals, bank):
        parts = []
        for spec in bank:
            v = float((vals or {}).get(spec["name"], 0.0))
            w = magnitude_word(v)
            if w:
                parts.append(f"{w} {spec['right_desc'] if v > 0 else spec['left_desc']}")
        if not parts:
            return ""
        return "Style for the next sentences, make the writing: " + "; ".join(parts) + "."

    def user_message(premise, instruction="", started=True):
        parts = []
        if premise and premise.strip():
            parts.append("Story premise: " + premise.strip())
        parts.append("Continue the story." if started else "Begin the story.")
        if instruction:
            parts.append(instruction)
        return "\n\n".join(parts)

    def chatml(system, user):
        return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"

    def fix_think(prompt, has_think):
        """Make sure a Qwen-style prompt ends in non-thinking mode (empty think block)."""
        if not has_think:
            return prompt
        k = prompt.rfind("<|im_start|>assistant")
        if k < 0:
            return prompt
        tail = prompt[k:]
        if "</think>" in tail:
            return prompt
        if "<think>" in tail:
            return prompt.rstrip("\n") + "\n\n</think>\n\n"
        return prompt + "<think>\n\n</think>\n\n"

    def clean_word(w, limit=30):
        w = " ".join((w or "").split())[:limit]
        return w.strip(" .,:;/\\|-")

    def words_spec(name, left, right):
        left, right = clean_word(left), clean_word(right)
        if not left or not right:
            raise ValueError("Give both words, e.g. calm and tense.")
        if left.lower() == right.lower():
            raise ValueError("The two words must differ.")
        name = clean_word(name) or f"{left}–{right}"
        return {"name": name, "left": left, "right": right, "left_desc": f"extremely {left}", "right_desc": f"extremely {right}", "kind": "words"}

    def passages_spec(name, left_text, right_text):
        lt, rt = (left_text or "").strip(), (right_text or "").strip()
        if len(lt.split()) < 12 or len(rt.split()) < 12:
            raise ValueError("Each passage needs at least 12 words (30 or more works better).")
        name = clean_word(name) or "my style"
        return {
            "name": name,
            "left": "left sample",
            "right": "right sample",
            "left_desc": f'written like this sample: "{short(lt, 220)}"',
            "right_desc": f'written like this sample: "{short(rt, 220)}"',
            "kind": "passages",
            "left_text": lt,
            "right_text": rt,
        }

    def spec_from_inputs(name, left_word, right_word, left_text, right_text):
        if (left_text or "").strip() or (right_text or "").strip():
            return passages_spec(name, left_text, right_text)
        return words_spec(name, left_word, right_word)

    def mix_spec(name, parts, bank):
        by = {d["name"]: d for d in bank}
        parts = {k: float(v) for k, v in parts.items() if k in by}
        if not parts:
            raise ValueError("No dials to mix.")
        desc = "; ".join(f"{magnitude_word(v) or 'slightly'} {by[k]['right_desc'] if v > 0 else by[k]['left_desc']}" for k, v in parts.items())
        name = clean_word(name) or ("mix: " + " + ".join(parts))[:30]
        return {
            "name": name,
            "left": "less",
            "right": "more",
            "left_desc": f"the opposite of this: {desc}",
            "right_desc": desc,
            "kind": "mix",
            "parts": parts,
        }

    def passage_prefixes(text, step=6, max_n=24):
        w = text.split()
        cuts = list(range(min(step, len(w)), len(w) + 1, step))
        if not cuts or cuts[-1] != len(w):
            cuts.append(len(w))
        if len(cuts) > max_n:
            cuts = [cuts[round(i * (len(cuts) - 1) / (max_n - 1))] for i in range(max_n)]
        return [" ".join(w[:c]) for c in cuts]

    def contrast_prompts(spec):
        """(positive, negative) lists of (user message, assistant prefix) for a dial."""
        if spec.get("kind") == "passages":
            pos = [(user_message("", ""), p) for p in passage_prefixes(spec["right_text"])]
            neg = [(user_message("", ""), p) for p in passage_prefixes(spec["left_text"])]
            return pos, neg
        frs = fragments()
        pos = [(user_message("", f"Make the writing {spec['right_desc']}."), f) for f in frs]
        neg = [(user_message("", f"Make the writing {spec['left_desc']}."), f) for f in frs]
        return pos, neg

    def apply_preset(old, pins, preset, names):
        """New dial values: pinned dials keep their value, every other dial takes the preset's (0 if absent)."""
        pins = set(pins or [])
        return {n: (float(old.get(n, 0.0)) if n in pins else float(preset.get(n, 0.0))) for n in names}

    def parse_proposals(text, n=4):
        out, seen = [], set()

        def add(left, right, why=""):
            left, right = clean_word(str(left)), clean_word(str(right))
            if not left or not right or left.lower() == right.lower():
                return
            if len(left.split()) > 3 or len(right.split()) > 3:
                return
            key = (left.lower(), right.lower())
            if key in seen:
                return
            seen.add(key)
            out.append({"left": left, "right": right, "why": short(str(why or ""), 120)})

        m = re.search(r"\[.*\]", text or "", re.S)
        if m:
            try:
                for item in json.loads(m.group(0)):
                    if isinstance(item, dict):
                        add(item.get("left", ""), item.get("right", ""), item.get("why", ""))
            except Exception:
                pass
        if not out:
            for line in (text or "").splitlines():
                mm = re.search(r"([A-Za-z][\w \-']{0,30}?)\s*(?:/|↔|<->|vs\.?|versus)\s*([A-Za-z][\w \-']{0,30})", line)
                if mm:
                    add(mm.group(1), mm.group(2), "")
        return out[:n]

    def export_story_md(story, premise):
        head = f"_Premise: {premise.strip()}_\n\n" if (premise or "").strip() else ""
        return head + story_text(story).strip() + "\n"

    def export_story_json(story, premise, bank, vals, pins, presets, model_id, cfg):
        return json.dumps(
            {
                "format": "steer-studio.session.v1",
                "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
                "model": model_id,
                "premise": premise or "",
                "story": story,
                "dials": {
                    "values": nonzero(vals),
                    "pins": list(pins or []),
                    "custom": [d for d in bank if d.get("kind") != "builtin"],
                },
                "presets": {k: v for k, v in presets.items() if k not in BUILTIN_PRESETS},
                "settings": cfg,
            },
            ensure_ascii=False,
            indent=1,
        )

    def export_dials_json(bank):
        return json.dumps({"format": "steer-studio.dials.v1", "dials": [d for d in bank if d.get("kind") != "builtin"]}, ensure_ascii=False, indent=1)

    def export_presets_json(presets):
        return json.dumps(
            {"format": "steer-studio.presets.v1", "presets": {k: v for k, v in presets.items() if k not in BUILTIN_PRESETS}},
            ensure_ascii=False,
            indent=1,
        )

    def clean_spec(d):
        kind = d.get("kind")
        if kind not in ("words", "passages", "mix", "builtin"):
            raise ValueError(f"unknown dial kind: {kind}")
        if kind == "words":
            return words_spec(d.get("name", ""), d.get("left", ""), d.get("right", ""))
        if kind == "passages":
            return passages_spec(d.get("name", ""), d.get("left_text", ""), d.get("right_text", ""))
        if kind == "mix":
            s = {k: d[k] for k in ("name", "left", "right", "left_desc", "right_desc") if k in d}
            s.update(kind="mix", parts={str(k): float(v) for k, v in (d.get("parts") or {}).items()})
            return s
        return d

    def clean_entry(e):
        if not isinstance(e, dict) or not isinstance(e.get("text"), str):
            raise ValueError("bad story entry")
        return make_entry(e["text"], "you" if e.get("by") == "you" else "model", str(e.get("mode") or ""), nonzero(e.get("vals") or {}), e.get("gain"), e.get("guard"))

    def parse_import(text):
        obj = json.loads(text)
        fmt = str(obj.get("format", ""))
        res = {"kind": None, "story": [], "values": {}, "pins": [], "dials": [], "presets": {}}
        if fmt.startswith("steer-studio.session"):
            res["kind"] = "session"
            res["story"] = [clean_entry(e) for e in obj.get("story", [])]
            dl = obj.get("dials", {})
            res["values"] = {str(k): float(v) for k, v in (dl.get("values") or {}).items()}
            res["pins"] = [str(p) for p in dl.get("pins") or []]
            res["dials"] = [clean_spec(d) for d in dl.get("custom") or []]
            res["presets"] = obj.get("presets") or {}
        elif fmt.startswith("steer-studio.dials"):
            res["kind"] = "dials"
            res["dials"] = [clean_spec(d) for d in obj.get("dials") or []]
        elif fmt.startswith("steer-studio.presets"):
            res["kind"] = "presets"
            res["presets"] = obj.get("presets") or {}
        else:
            raise ValueError("Not a Steer Studio file (no 'format' field).")
        res["presets"] = {str(k): {str(a): float(b) for a, b in v.items()} for k, v in res["presets"].items()}
        return res

    def wrap_rows(story, width=64, live=""):
        """Lay the story out in fixed-width lines; each line is a list of (sentence number or 'live', text)."""
        rows, cur, n = [], [], 0
        pieces = [(i, e["text"]) for i, e in enumerate(story, 1)] + ([("live", live)] if live else [])
        for key, text in pieces:
            for tok in re.findall(r"\n|[^\S\n]+|\S+", text):
                if tok == "\n":
                    rows.append(cur)
                    cur, n = [], 0
                elif tok.isspace():
                    if n:
                        cur.append((key, " "))
                        n += 1
                else:
                    if n and n + len(tok) > width:
                        if cur and cur[-1][1] == " ":
                            cur.pop()
                        rows.append(cur)
                        cur, n = [], 0
                    cur.append((key, tok))
                    n += len(tok)
        if cur:
            rows.append(cur)
        while rows and not rows[0]:
            rows.pop(0)
        merged = []
        for row in rows:
            out = []
            for key, t in row:
                if out and out[-1][0] == key:
                    out[-1] = (key, out[-1][1] + t)
                else:
                    out.append((key, t))
            merged.append(out)
        return merged

    def reading_label(spec, score):
        a = abs(float(score))
        word = spec["right"] if score > 0 else spec["left"]
        q = "slightly " if a < 0.35 else ("" if a < 0.7 else "very ")
        return f"{spec['name']}: {q}{word}", min(99, int(round(a * 100)))

    def entry_strength(e):
        if e.get("by") != "model" or e.get("mode") not in ("real", "both") or not e.get("vals"):
            return 0.0
        return min(1.0, sum(abs(v) for v in e["vals"].values()) * float(e.get("gain") or 1.0) / 3.0)

    def new_score():
        return {"pairs": {}}

    def score_update(sc, cands, chosen_key):
        label = f"{MODE_LABELS[cands['mode_a']]} vs {MODE_LABELS[cands['mode_b']]}"
        wins, rounds = sc["pairs"].get(label, [0, 0])
        return {"pairs": {**sc["pairs"], label: [wins + (1 if chosen_key == "a" else 0), rounds + 1]}}
    return (
        ABBREVIATIONS,
        BUILTIN_NAMES,
        BUILTIN_PRESETS,
        CJK_TERMINATORS,
        CLOSERS,
        FRAGMENT_BASE,
        MODEL_CHOICES,
        MODE_LABELS,
        OPENERS,
        PROPOSE_PROMPT,
        PROPOSE_SYSTEM,
        STUDIO_VERSION,
        TERMINATORS,
        THINK_TAGS,
        WRITER_SYSTEM,
        apply_preset,
        builtin_dials,
        chatml,
        clean_entry,
        clean_generated,
        clean_spec,
        clean_word,
        contrast_prompts,
        entry_strength,
        entry_summary,
        export_dials_json,
        export_presets_json,
        export_story_json,
        export_story_md,
        fix_think,
        fragments,
        is_interrupt,
        join_continuation,
        magnitude_word,
        make_entry,
        mix_spec,
        new_click,
        new_score,
        nonzero,
        parse_import,
        parse_proposals,
        passage_prefixes,
        passages_spec,
        reading_label,
        score_update,
        sentence_ends,
        short,
        slider_value,
        spec_from_inputs,
        split_complete,
        story_text,
        style_instruction,
        ui_make,
        user_entries,
        user_message,
        words_spec,
        wrap_rows,
    )


@app.cell(hide_code=True)
def _():
    def vnorm(x):
        return float((x * x).sum()) ** 0.5

    def layer_band(n_layers, lo, hi):
        if n_layers <= 0:
            return []
        a = max(0, min(int(round(lo * n_layers)), n_layers - 1))
        b = max(a + 1, min(int(round(hi * n_layers)), n_layers))
        return list(range(a, b))

    def compose_deltas(vals, units, norm_ref, band, gain, push, cap):
        """Per-layer steering vectors. Each dial's unit direction is weighted by its value;
        the sum is scaled so that dial 1.0 at gain 1.0 adds `push` x (activation size)
        spread over the band. The combined strength (in dial units) is capped at `cap`."""
        active = [(k, float(v)) for k, v in (vals or {}).items() if abs(float(v)) > 1e-6 and k in units]
        info = {"strength": 0.0, "effective": 0.0, "capped": [], "layers": len(band)}
        if not active or gain <= 0 or not band:
            return {}, info
        per = float(push) / len(band)
        out = {}
        for layer in band:
            acc = None
            for k, v in active:
                u = units[k].get(layer)
                if u is None:
                    continue
                acc = u * v if acc is None else acc + u * v
            if acc is None:
                continue
            s = vnorm(acc) * gain
            info["strength"] = max(info["strength"], s)
            scale = gain
            if cap > 0 and s > cap:
                scale = gain * cap / s
                info["capped"].append(layer)
            info["effective"] = max(info["effective"], min(s, cap) if cap > 0 else s)
            out[layer] = acc * (scale * per * float(norm_ref.get(layer, 1.0)))
        return out, info

    def mix_units(parts, units):
        """Unit directions of a weighted mix of dials, and the mix's average size in dial units."""
        names = [k for k, w in parts.items() if k in units and abs(float(w)) > 1e-9]
        if not names:
            raise ValueError("None of the mixed dials is built yet.")
        layers = set(units[names[0]])
        for k in names[1:]:
            layers &= set(units[k])
        out, sizes = {}, []
        for layer in sorted(layers):
            acc = None
            for k in names:
                t = units[k][layer] * float(parts[k])
                acc = t if acc is None else acc + t
            n = vnorm(acc)
            sizes.append(n)
            out[layer] = acc * (1.0 / n) if n > 0 else acc
        return out, (sum(sizes) / len(sizes) if sizes else 0.0)

    def repetition_flag(text):
        toks = re.findall(r"\w+|[^\w\s]", (text or "").lower())
        run = 1
        for a, b in zip(toks, toks[1:]):
            run = run + 1 if a == b else 1
            if run >= 5:
                return True
        if len(toks) < 8:
            return False
        grams = Counter(tuple(toks[i : i + 4]) for i in range(len(toks) - 3))
        return any(c >= 3 for c in grams.values())

    def junk_ratio(text):
        t = re.sub(r"\s", "", text or "")
        if not t:
            return 0.0
        ok = ".,;:!?'\"-—–…()«»“”‘’؟،。！？、"
        return sum(1 for ch in t if not (ch.isalnum() or ch in ok)) / len(t)

    def guard_verdict(nll, text, threshold):
        reasons = []
        if not (text or "").strip():
            reasons.append("wrote nothing usable")
        if nll is not None and nll > threshold:
            reasons.append(f"hard to read ({nll:.1f} > {threshold:.1f})")
        if repetition_flag(text):
            reasons.append("repeats itself")
        if junk_ratio(text) > 0.25:
            reasons.append("odd characters")
        return (not reasons), reasons
    return compose_deltas, guard_verdict, junk_ratio, layer_band, mix_units, repetition_flag, vnorm


@app.cell(hide_code=True)
def _(
    WRITER_SYSTEM,
    chatml,
    clean_generated,
    contrast_prompts,
    fix_think,
    fragments,
    is_interrupt,
    mix_units,
    sentence_ends,
    user_message,
):
    def hf_root():
        return os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")

    def dir_size(path):
        total = 0
        for root, _dirs, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return total

    MODEL_FILES = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken"]
    GPU_FULL_HELP = (
        "The GPU is already full ({free:.0f} GB free, the model needs about {need:.0f} GB). "
        "Usually an earlier start of this notebook still holds a model. Fix: close every tab of this notebook; "
        "in molab → Your work → this notebook → ⋯ → Shutdown notebook; wait a minute; open the app link in one tab only."
    )

    def fetch_model(repo, on_progress=None):
        """Download a model into the Hugging Face cache, reporting bytes as they arrive."""
        if os.path.isdir(repo):
            return repo, dir_size(repo)
        from huggingface_hub import HfApi, snapshot_download

        total = 0
        try:
            info = HfApi().model_info(repo, files_metadata=True)
            total = sum((s.size or 0) for s in info.siblings if any(fnmatch(s.rfilename, p) for p in MODEL_FILES))
        except Exception:
            total = 0
        root = hf_root()
        os.makedirs(root, exist_ok=True)
        repo_dir = os.path.join(root, "hub", "models--" + repo.replace("/", "--"))
        have = dir_size(repo_dir) if os.path.isdir(repo_dir) else 0
        free = shutil.disk_usage(root).free
        if total and total - have > free * 0.97:
            raise RuntimeError(
                f"Not enough disk space: this model needs about {(total - have) / 1e9:.0f} GB more, "
                f"{free / 1e9:.0f} GB free. Pick the FP8 or 9B model."
            )
        start = dir_size(root)
        box = {}

        def run():
            try:
                box["path"] = snapshot_download(repo, allow_patterns=MODEL_FILES, max_workers=16)
            except BaseException as e:  # reported in the main thread
                box["err"] = e

        th = threading.Thread(target=run, daemon=True)
        th.start()
        t0 = time.time()
        while th.is_alive():
            th.join(2.0)
            if on_progress:
                done = max(0, dir_size(root) - start) + have
                on_progress(min(done, total) if total else done, total, time.time() - t0)
        if "err" in box:
            raise box["err"]
        return box["path"], total

    def environment_report():
        env = {"gpu": None, "gpu_mem_gb": 0.0, "cc": None, "torch": None, "cuda_ok": False, "transformers": None, "qwen35": False, "disk_free_gb": None, "notes": []}
        try:
            import torch

            env["torch"] = torch.__version__
            if torch.cuda.is_available():
                p = torch.cuda.get_device_properties(0)
                env["gpu"], env["gpu_mem_gb"], env["cc"] = p.name, p.total_memory / 1e9, f"{p.major}.{p.minor}"
                try:
                    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
                    float((a @ a).float().sum())
                    env["cuda_ok"] = True
                except Exception as e:
                    env["notes"].append(f"GPU test failed: {e}")
        except Exception as e:
            env["notes"].append(f"PyTorch is not available: {e}")
        try:
            import transformers

            env["transformers"] = transformers.__version__
            try:
                from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

                env["qwen35"] = "qwen3_5" in CONFIG_MAPPING_NAMES
            except Exception:
                env["qwen35"] = hasattr(transformers, "Qwen3_5ForConditionalGeneration")
        except Exception as e:
            env["notes"].append(f"transformers is not available: {e}")
        try:
            os.makedirs(hf_root(), exist_ok=True)
            env["disk_free_gb"] = shutil.disk_usage(hf_root()).free / 1e9
        except Exception as e:
            env["notes"].append(f"Disk check failed: {e}")
        return env

    def find_decoder_layers(model):
        """The language model's list of decoder layers (the longest ModuleList of *Layer/*Block outside the vision tower)."""
        import torch

        best = None
        for name, mod in model.named_modules():
            if not isinstance(mod, torch.nn.ModuleList) or len(mod) < 2:
                continue
            low = name.lower()
            if any(t in low for t in ("visual", "vision", "audio", "mtp", "encoder")):
                continue
            cls = type(mod[0]).__name__
            if ("Layer" in cls or "Block" in cls) and (best is None or len(mod) > len(best[1])):
                best = (name, mod)
        if best is None:
            raise RuntimeError("Could not find the model's decoder layers.")
        return best

    def output_hidden(out):
        return out[0] if isinstance(out, (tuple, list)) else out

    def registry():
        """Process-wide store. In app view every browser tab (and every reload) is its own session,
        and molab can run several sessions in one process: they must share one model, not load one each."""
        import sys
        import types

        reg = sys.modules.get("_steer_studio_shared")
        if reg is None:
            fresh = types.ModuleType("_steer_studio_shared")
            fresh.lock = threading.Lock()
            fresh.gen_lock = threading.RLock()
            fresh.models = {}
            reg = sys.modules.setdefault("_steer_studio_shared", fresh)
        return reg

    def shared_model(key, factory, progress=None, expected=30.0):
        """Load a model once per process; a second caller waits for the first load and reuses it."""
        reg = registry()
        with reg.lock:
            entry = reg.models.get(key)
            if entry is None:
                box = {}

                def run():
                    try:
                        box["model"] = factory()
                    except BaseException as e:  # reported to every waiting caller
                        box["err"] = e

                entry = {"thread": threading.Thread(target=run, daemon=True), "box": box, "t0": time.time()}
                reg.models[key] = entry
                entry["thread"].start()
        while entry["thread"].is_alive():
            entry["thread"].join(1.0)
            if progress:
                progress("load", min(time.time() - entry["t0"], expected * 0.95), expected, "")
        if "err" in entry["box"]:
            with reg.lock:
                if reg.models.get(key) is entry:
                    reg.models.pop(key)
            raise entry["box"]["err"]
        return entry["box"]["model"]

    def release_model(key):
        reg = registry()
        with reg.lock:
            reg.models.pop(key, None)

    class SteerEngine:
        """Real activation steering on a Hugging Face model, through forward hooks on decoder layers."""

        kind = "real"

        def __init__(self, model_id):
            self.model_id = model_id
            self.model = None
            self.tok = None
            self.layers = []
            self.layer_path = ""
            self.n_layers = 0
            self.hidden = 0
            self.device = None
            self.norm_ref = {}
            self.units = {}
            self.sep = {}
            self.stats = {}
            self.has_think = False
            self.eos_ids = []
            self.pad_id = None
            self.key = None
            self.half = {}
            self.neutral = None

        # ---------- loading
        def load(self, progress=None):
            import torch
            import transformers
            from transformers import AutoConfig, AutoTokenizer

            t0 = time.time()

            def dl(done, total, secs):
                if progress:
                    rate = done / 1e6 / max(secs, 1e-6)
                    note = f"{done / 1e9:.1f} of {total / 1e9:.1f} GB · {rate:.0f} MB/s" if total else f"{done / 1e9:.1f} GB · {rate:.0f} MB/s"
                    progress("download", done, total, note)

            if progress:
                progress("download", 0, 0, "checking the model files")
            path, size = fetch_model(self.model_id, dl)
            self.stats["download_s"] = round(time.time() - t0, 1)
            self.stats["model_gb"] = round(size / 1e9, 1)
            if progress and size:
                progress("plan", size, 0)
            self.key = (os.path.abspath(path), "bf16")
            shared = self.key in registry().models
            free, _total = torch.cuda.mem_get_info()
            if size and not shared and free < size * 1.05:
                raise RuntimeError(GPU_FULL_HELP.format(free=free / 1e9, need=size / 1e9))
            t1 = time.time()
            cfg = AutoConfig.from_pretrained(path)
            arch = (getattr(cfg, "architectures", None) or [None])[0]
            cls = getattr(transformers, arch, None) if arch else None
            if cls is None or not hasattr(cls, "from_pretrained"):
                cls = transformers.AutoModelForCausalLM
            ver = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
            kw = {"device_map": "cuda", ("dtype" if ver >= (4, 56) else "torch_dtype"): torch.bfloat16}
            expected = max(5.0, size / 2e9) if size else 30.0
            self.model = shared_model(self.key, lambda: cls.from_pretrained(path, **kw).eval(), progress, expected)
            self.stats["shared"] = shared
            self.tok = AutoTokenizer.from_pretrained(path)
            if self.tok.pad_token_id is None:
                self.tok.pad_token = self.tok.eos_token
            self.pad_id = self.tok.pad_token_id
            self.layer_path, self.layers = find_decoder_layers(self.model)
            self.n_layers = len(self.layers)
            tc = getattr(cfg, "text_config", None) or cfg
            self.hidden = int(getattr(tc, "hidden_size", 0) or 0)
            self.device = self.model.get_input_embeddings().weight.device
            vocab = self.tok.get_vocab()
            self.has_think = "<think>" in vocab and "</think>" in vocab
            eos = getattr(self.model.generation_config, "eos_token_id", None)
            eos = eos if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
            extra = [self.tok.eos_token_id] + [vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in vocab]
            self.eos_ids = sorted({int(x) for x in list(eos) + extra if x is not None})
            self.stats["load_s"] = round(time.time() - t1, 1)
            self.stats["gpu_gb"] = round(torch.cuda.memory_allocated() / 1e9, 1)
            self.stats["class"] = type(self.model).__name__
            self.stats["layers_at"] = self.layer_path
            return self

        def unload(self):
            if getattr(self, "key", None):
                release_model(self.key)
            self.units, self.layers, self.model = {}, [], None
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass

        # ---------- prompts
        def chat(self, system, user, prefix=""):
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            s = None
            try:
                s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except Exception:
                s = None
            if not isinstance(s, str) or not s:
                s = chatml(system, user)
            return fix_think(s, self.has_think) + prefix

        def encode(self, text):
            return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

        # ---------- reading activations
        def _capture(self, texts, batch=8):
            """Residual-stream output of every decoder layer at the last token of each text: [N, layers, hidden] (float32, CPU)."""
            import torch

            out = None
            store, where = {}, {}

            def make_hook(i):
                def hook(_mod, _inp, outp):
                    h = output_hidden(outp)
                    store[i] = h.detach()[where["rows"], where["cols"]].float().cpu()

                return hook

            registry().gen_lock.acquire()
            hooks = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(self.layers)]
            old_side = self.tok.padding_side
            self.tok.padding_side = "right"
            try:
                for s in range(0, len(texts), batch):
                    chunk = texts[s : s + batch]
                    enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
                    ids, am = enc.input_ids.to(self.device), enc.attention_mask.to(self.device)
                    where["rows"] = torch.arange(len(chunk), device=self.device)
                    where["cols"] = am.sum(1) - 1
                    with torch.no_grad():
                        try:
                            self.model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=1)
                        except TypeError:
                            self.model(input_ids=ids, attention_mask=am, use_cache=False)
                    block = torch.stack([store[i] for i in range(self.n_layers)], dim=1)
                    out = block if out is None else torch.cat([out, block], 0)
            finally:
                self.tok.padding_side = old_side
                for h in hooks:
                    h.remove()
                registry().gen_lock.release()
            if self.hidden == 0 and out is not None:
                self.hidden = int(out.shape[-1])
            return out

        def _token_ranges(self, text, spans):
            import bisect

            enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
            starts = [a for a, _b in enc["offset_mapping"]]
            out = []
            for a, b in spans:
                i = max(0, bisect.bisect_right(starts, a) - 1)
                j = max(i + 1, bisect.bisect_left(starts, b))
                out.append((i, j))
            return enc["input_ids"], out

        def _span_means(self, texts, spans, layers=None):
            """Mean activation over a character span of each text: [N, layers, hidden] (float32, CPU)."""
            import torch

            layers = list(range(self.n_layers)) if layers is None else layers
            rows = []
            with registry().gen_lock:
                for text, span in zip(texts, spans):
                    ids, (rng,) = self._token_ranges(text, [span])
                    got = {}

                    def make(li, rng=rng):
                        def hook(_m, _i, out):
                            got[li] = output_hidden(out)[0, rng[0] : rng[1]].float().mean(0).cpu()

                        return hook

                    handles = [self.layers[li].register_forward_hook(make(li)) for li in layers]
                    try:
                        with torch.no_grad():
                            try:
                                self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=False, logits_to_keep=1)
                            except TypeError:
                                self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=False)
                    finally:
                        for h in handles:
                            h.remove()
                    rows.append(torch.stack([got[li] for li in layers]))
            return torch.stack(rows)

        def calibrate_norms(self):
            head = self.chat(WRITER_SYSTEM, user_message("", ""), "")
            texts = [head + f for f in fragments()]
            x = self._capture(texts)
            norms = x.norm(dim=-1).mean(0)
            self.norm_ref = {i: float(norms[i]) for i in range(self.n_layers)}
            # neutral writing, averaged over each fragment's own tokens: the yardstick for readings
            self.neutral = self._span_means(texts, [(len(head), len(t)) for t in texts])

        def build_dial(self, spec, progress=None):
            name = spec["name"]
            if spec.get("kind") == "mix":
                self.units[name], scale = mix_units(spec["parts"], self.units)
                self.sep[name] = None
                return {"sep": None, "scale": scale}
            pos, neg = contrast_prompts(spec)
            tp = [self.chat(WRITER_SYSTEM, u, p) for u, p in pos]
            tn = [self.chat(WRITER_SYSTEM, u, p) for u, p in neg]
            x = self._capture(tp + tn)
            diff = x[: len(tp)].mean(0) - x[len(tp) :].mean(0)
            size = diff.norm(dim=-1).clamp_min(1e-8)
            unit = diff / size[:, None]
            self.units[name] = {i: unit[i].to(self.device) for i in range(self.n_layers)}
            self.sep[name] = {i: float(size[i]) / max(self.norm_ref.get(i, 1.0), 1e-6) for i in range(self.n_layers)}
            self.half[name] = {i: float(size[i]) / 2.0 for i in range(self.n_layers)}
            mid = self.n_layers // 2
            return {"sep": round(self.sep[name][mid], 3), "layer": mid}

        # ---------- steering
        @contextlib.contextmanager
        def steer(self, deltas, keep_scale=True):
            import torch

            hooks = []

            def make_hook(d):
                def hook(_mod, _inp, outp):
                    h = output_hidden(outp)
                    h32 = h.float()
                    new = h32 + d
                    if keep_scale:
                        new = new * (h32.norm(dim=-1, keepdim=True) / new.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                    new = new.to(h.dtype)
                    if isinstance(outp, tuple):
                        return (new,) + tuple(outp[1:])
                    if isinstance(outp, list):
                        return [new] + list(outp[1:])
                    return new

                return hook

            try:
                for layer, d in (deltas or {}).items():
                    hooks.append(self.layers[layer].register_forward_hook(make_hook(d.to(self.device, torch.float32))))
                yield
            finally:
                for h in hooks:
                    h.remove()

        def generate(self, prompt, deltas=None, keep_scale=True, n_sent=3, temperature=0.85, top_p=0.92, seed=None, on_text=None, max_new=None, hint=None):
            import torch
            from transformers import StoppingCriteria, StoppingCriteriaList

            tok = self.tok
            ids = self.encode(prompt)
            n0 = ids.shape[1]
            max_new = int(max_new or (n_sent * 70 + 24 if n_sent else 400))
            live = {"ids": [], "t": 0.0}

            class Streamer:
                def __init__(self):
                    self.first = True

                def put(self, value):
                    if self.first:
                        self.first = False
                        return
                    live["ids"].extend(int(x) for x in value.reshape(-1).tolist())
                    now = time.time()
                    if on_text and now - live["t"] > 0.12:
                        live["t"] = now
                        on_text(clean_generated(tok.decode(live["ids"], skip_special_tokens=True)))

                def end(self):
                    pass

            class SentenceStop(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    done = False
                    if n_sent:
                        txt = clean_generated(tok.decode(input_ids[0, n0:], skip_special_tokens=True))
                        done = len(sentence_ends(txt)) >= n_sent
                    return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

            if seed is not None:
                torch.manual_seed(int(seed))
                torch.cuda.manual_seed_all(int(seed))
            kw = dict(
                max_new_tokens=max_new,
                do_sample=temperature > 0,
                pad_token_id=self.pad_id,
                eos_token_id=self.eos_ids or None,
                streamer=Streamer(),
                stopping_criteria=StoppingCriteriaList([SentenceStop()]),
                repetition_penalty=1.05,
            )
            if temperature > 0:
                kw.update(temperature=float(temperature), top_p=float(top_p), top_k=50)
            t0 = time.time()
            interrupted = False
            with registry().gen_lock, self.steer(deltas or {}, keep_scale):
                try:
                    with torch.no_grad():
                        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
                    gen = [int(x) for x in out[0, n0:].tolist()]
                except BaseException as e:
                    if not is_interrupt(e):
                        raise
                    interrupted, gen = True, list(live["ids"])
            eos = set(self.eos_ids)
            finished = bool(gen) and gen[-1] in eos
            while gen and (gen[-1] in eos or gen[-1] == self.pad_id):
                gen.pop()
            if len(gen) >= max_new - 1:
                finished = True
            text = clean_generated(tok.decode(gen, skip_special_tokens=True))
            if on_text:
                on_text(text)
            return {"text": text, "ids": gen, "finished": finished, "interrupted": interrupted, "seconds": time.time() - t0, "tokens": len(gen)}

        def nll(self, prompt, gen_ids):
            """Average surprise (nats per token) of the generated tokens under the plain model."""
            import torch

            if not gen_ids:
                return None
            p = self.encode(prompt)[0].tolist()
            full = torch.tensor([p + list(gen_ids)], device=self.device)
            k = len(gen_ids)
            with registry().gen_lock, torch.no_grad():
                try:
                    logits = self.model(input_ids=full, use_cache=False, logits_to_keep=k + 1).logits
                except TypeError:
                    logits = self.model(input_ids=full, use_cache=False).logits
            lp = torch.log_softmax(logits[0, -(k + 1) : -1].float(), dim=-1)
            return float(-lp.gather(1, full[0, -k:][:, None]).mean())

        def free_text(self, system, user, max_new=500, temperature=0.6):
            r = self.generate(self.chat(system, user, ""), {}, True, n_sent=None, temperature=temperature, top_p=0.9, max_new=max_new)
            return r["text"]

        def readout(self, prompt, spans, names, layer, texts=None):
            """Per sentence and dial: how far the sentence's mean activation lies along the dial direction,
            in standard deviations of neutral writing, squashed to −1…+1."""
            import math

            import torch

            ids, ranges = self._token_ranges(prompt, spans)
            got = {}

            def hook(_m, _i, out):
                h = output_hidden(out)[0].float()
                got["m"] = torch.stack([h[a:b].mean(0) for a, b in ranges])

            with registry().gen_lock:
                handle = self.layers[layer].register_forward_hook(hook)
                try:
                    with torch.no_grad():
                        try:
                            self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=False, logits_to_keep=1)
                        except TypeError:
                            self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=False)
                finally:
                    handle.remove()
            m = got["m"]
            ref = self.neutral[:, layer].to(m.device) if self.neutral is not None else None
            out = [{} for _ in ranges]
            for name in names:
                if name not in self.units or ref is None:
                    continue
                u = self.units[name][layer].to(m.device).float()
                base = ref @ u
                mu, sd = float(base.mean()), max(float(base.std()), 1e-6)
                for k, v in enumerate(((m @ u - mu) / sd).tolist()):
                    out[k][name] = round(math.tanh(v / 3.0), 3)
            return out

    MOCK_CORPUS = [
        ("The lamp flickered once, then held its small yellow light.", {"tension": 0.3, "vividness": 0.5}),
        ("Somewhere below, a door slammed, and nobody breathed.", {"tension": 1, "darkness": 0.5, "pace": 0.4}),
        ("She laughed so hard the tea went up her nose.", {"humour": 1, "mood": 0.8, "formality": -0.6, "tone": 0.5}),
        ("It was, by any reasonable measure, an extremely ordinary Tuesday.", {"humour": 0.5, "surprise": -0.6}),
        ("Run.", {"pace": 1, "tension": 0.9, "sentence length": -1}),
        ("The rain kept on, patient and grey, filling the gutters one slow drop at a time.", {"pace": -0.8, "mood": -0.6, "vividness": 0.6, "sentence length": 0.7}),
        ("I remember thinking that I had never been so happy, and that it could not possibly last.", {"point of view": 1, "mood": 0.4, "tone": 0.6, "sentence length": 0.6}),
        ("The man in the grey coat crossed the square without looking up.", {"point of view": -0.8, "tone": -0.5}),
        ("And then the floor simply wasn't there anymore.", {"surprise": 1, "tension": 0.6, "pace": 0.6}),
        ("Grandma's kitchen smelled of cinnamon, warm bread and oranges.", {"tone": 1, "vividness": 0.9, "darkness": -0.8, "mood": 0.6}),
        ("The body had been there for days.", {"darkness": 1, "tension": 0.6, "sentence length": -0.5, "tone": -0.6}),
        ("Yo, he said, grabbing a fistful of chips, this is gonna be epic.", {"formality": -1, "humour": 0.4, "mood": 0.5}),
        ("It is a truth seldom acknowledged that the sea forgives nothing and forgets less.", {"formality": 1, "darkness": 0.3, "sentence length": 0.5}),
        ("They waited.", {"sentence length": -1, "pace": -0.3, "tension": 0.4}),
        ("Everything happened exactly as the timetable promised.", {"surprise": -1, "tension": -0.6}),
        ("The puppy tripped over its own ears and looked deeply offended about it.", {"humour": 1, "tone": 0.8, "darkness": -0.7}),
        ("Cold light, steel walls, no windows.", {"sentence length": -1, "tone": -0.8, "vividness": 0.4, "darkness": 0.4}),
        ("Sunlight spilled across the meadow, gold and green and humming with bees.", {"mood": 1, "vividness": 1, "darkness": -0.8, "pace": -0.3}),
        ("He told himself it didn't matter, and almost believed it.", {"point of view": 0.7, "mood": -0.6}),
        ("Nothing much happened for a while, and that was fine.", {"tension": -1, "pace": -0.7, "mood": 0.2}),
        ("Without warning, the letter burst into blue flame in her hands.", {"surprise": 1, "vividness": 0.6, "tension": 0.5}),
        ("The meeting was adjourned at four o'clock, as scheduled.", {"formality": 0.8, "surprise": -0.8, "tone": -0.6}),
        ("Her heart was hammering so loudly she was sure they could hear it.", {"tension": 1, "point of view": 0.6, "pace": 0.5}),
        ("Snow fell softly on the sleeping village, and all was well.", {"tension": -0.8, "tone": 0.7, "darkness": -0.6, "mood": 0.5}),
    ]
    MOCK_PROPOSALS = [
        {"left": "safe", "right": "haunted", "why": "the house could turn either way"},
        {"left": "trusting", "right": "suspicious", "why": "nobody's motives are clear yet"},
        {"left": "hopeful", "right": "doomed", "why": "the ending is still open"},
        {"left": "ordinary", "right": "magical", "why": "small strange details keep appearing"},
        {"left": "lonely", "right": "together", "why": "the hero is on her own so far"},
        {"left": "quiet", "right": "loud", "why": "most scenes happen at night"},
    ]

    class MockEngine:
        """Practice mode: the same interface as SteerEngine with canned sentences and no model."""

        kind = "mock"

        def __init__(self, delay=0.004):
            self.model_id = "practice"
            self.n_layers, self.hidden = 12, 16
            self.units, self.sep, self.norm_ref, self.stats = {}, {}, {}, {}
            self.has_think = False
            self.delay = delay
            self._last_strength = 0.0

        def load(self, progress=None):
            if progress:
                progress("load", 1, 1, "practice mode: nothing to download")
            self.stats.update(download_s=0.0, load_s=0.0, gpu_gb=0.0, **{"class": "MockEngine", "layers_at": "-"})
            return self

        def unload(self):
            self.units = {}

        def chat(self, system, user, prefix=""):
            return chatml(system, user) + prefix

        def calibrate_norms(self):
            self.norm_ref = {i: 1.0 for i in range(self.n_layers)}

        def build_dial(self, spec, progress=None):
            import numpy as np

            name = spec["name"]
            if spec.get("kind") == "mix":
                self.units[name], scale = mix_units(spec["parts"], self.units)
                return {"sep": None, "scale": scale}
            rs = np.random.RandomState(sum(ord(c) * (i + 1) for i, c in enumerate(name)) % (2**31))
            self.units[name] = {}
            for i in range(self.n_layers):
                v = rs.randn(self.hidden)
                self.units[name][i] = v / np.linalg.norm(v)
            self.sep[name] = {i: 0.2 for i in range(self.n_layers)}
            return {"sep": 0.2, "layer": self.n_layers // 2}

        def generate(self, prompt, deltas=None, keep_scale=True, n_sent=3, temperature=0.85, top_p=0.92, seed=None, on_text=None, max_new=None, hint=None):
            hint = hint or {}
            rng = random.Random(seed if seed is not None else time.time_ns())
            self._last_strength = float(hint.get("strength", 0.0)) if deltas else 0.0
            t0 = time.time()
            if n_sent is None:
                text = json.dumps(MOCK_PROPOSALS)
            elif self._last_strength > 3.2:
                text = " the the the the the dark dark dark dark." * 2
            else:
                # like the real model: the dials only count when they steer or are written into the prompt
                vals = (hint.get("vals") or {}) if (deltas or "Style for the next sentences" in (prompt or "")) else {}
                scored = sorted(MOCK_CORPUS, key=lambda st: -(sum(vals.get(k, 0) * w for k, w in st[1].items()) + rng.uniform(0, 0.8)))
                picks = rng.sample(scored[:6], k=min(n_sent, 6))
                text = " " + " ".join(p[0] for p in picks) + " Then"
            shown = ""
            interrupted = False
            try:
                for i in range(0, len(text), 4):
                    shown = text[: i + 4]
                    if on_text:
                        on_text(shown)
                    if self.delay:
                        time.sleep(self.delay)
            except BaseException as e:
                if not is_interrupt(e):
                    raise
                interrupted = True
            text = shown if interrupted else text
            return {"text": text, "ids": None, "finished": n_sent is None, "interrupted": interrupted, "seconds": time.time() - t0, "tokens": len(text.split())}

        def nll(self, prompt, gen_ids):
            return 0.7 + 0.6 * self._last_strength**2  # roughly the 27B: 0.66 plain, ~2.5 at strength 2

        def readout(self, prompt, spans, names, layer, texts=None):
            tags = {t: w for t, w in MOCK_CORPUS}
            return [{n: float(tags.get((t or "").strip(), {}).get(n, 0.0)) for n in names} for t in (texts or [""] * len(spans))]

        def free_text(self, system, user, max_new=500, temperature=0.6):
            return self.generate(self.chat(system, user), n_sent=None)["text"]
    return (
        GPU_FULL_HELP,
        MOCK_CORPUS,
        MOCK_PROPOSALS,
        MODEL_FILES,
        MockEngine,
        SteerEngine,
        dir_size,
        environment_report,
        fetch_model,
        find_decoder_layers,
        hf_root,
        output_hidden,
        registry,
        release_model,
        shared_model,
    )


@app.cell(hide_code=True)
def _(
    MODE_LABELS,
    MockEngine,
    PROPOSE_PROMPT,
    PROPOSE_SYSTEM,
    SteerEngine,
    WRITER_SYSTEM,
    compose_deltas,
    entry_strength,
    entry_summary,
    guard_verdict,
    join_continuation,
    layer_band,
    make_entry,
    nonzero,
    parse_proposals,
    reading_label,
    split_complete,
    story_text,
    style_instruction,
    user_message,
    wrap_rows,
):
    STORY_CSS = """<style>
    .ss-pane{font-family:Georgia,'Times New Roman',serif;font-size:1.1rem;line-height:1.7;padding:1rem 1.2rem;border:1px solid rgba(127,127,127,.35);border-radius:10px;min-height:8rem;white-space:pre-wrap}
    .ss-n{font-family:system-ui,sans-serif;font-size:.6rem;color:#999;vertical-align:super;margin:0 2px 0 1px;user-select:none}
    .ss-you{color:#2f63b8;font-style:italic}
    .ss-warn{text-decoration:underline dotted #d98a00}
    .ss-live{background:rgba(255,200,60,.28)}
    .ss-cursor{animation:ssblink 1s step-end infinite}
    @keyframes ssblink{50%{opacity:0}}
    .ss-meta{font-family:system-ui,sans-serif;font-size:.8rem;color:#888;margin-top:.35rem}
    .ss-empty{color:#999;font-style:italic}
    .ss-future{opacity:.28}
    </style>"""

    def story_view(story, engine=None, live="", status="", numbers=True, cut=None):
        cut = len(story) if cut is None else cut
        parts = [STORY_CSS, '<div class="ss-pane">']
        if not story and not live:
            parts.append('<span class="ss-empty">Your story appears here. Type a premise, set the dials in the sidebar and press ✍ Write, or type your own opening and press Add.</span>')
        for i, e in enumerate(story, 1):
            cls = "ss-s" + (" ss-you" if e.get("by") == "you" else "") + (" ss-warn" if (e.get("guard") or {}).get("warn") else "")
            cls += " ss-future" if i > cut else ""
            parts.append(f'<span class="{cls}" title="{html.escape(entry_summary(i, e))}">{html.escape(e["text"])}</span>')
            if numbers:
                parts.append(f'<span class="ss-n">{i}</span>')
        if live:
            parts.append(f'<span class="ss-live">{html.escape(live)}</span><span class="ss-cursor">▌</span>')
        parts.append("</div>")
        words = len(re.findall(r"\w+", story_text(story)))
        meta = [f"{len(story)} sentences · {words} words"]
        if cut < len(story):
            meta.append(f"knob at {cut}: the faded {len(story) - cut} will be replaced when you write")
        if engine is not None:
            meta.append(f"model: {engine.model_id}")
        if status:
            meta.append(status)
        parts.append(f'<div class="ss-meta">{html.escape(" · ".join(meta))}</div>')
        return mo.Html("".join(parts))

    SPACE_CSS = """<style>
    .sp-pane{background:#0b0b0d;color:#d6d6d6;font-family:'JetBrains Mono','Fira Code',ui-monospace,Menlo,Consolas,monospace;font-size:12.5px;line-height:1.6;padding:18px 12px;border-radius:10px;overflow-x:auto;min-height:9rem}
    .sp-row{display:grid;grid-template-columns:3ch 9ch 65ch minmax(18ch,1fr);column-gap:12px;white-space:pre;min-height:1.6em}
    .sp-num{color:#4d4d4d;text-align:right}
    .sp-bar{color:#1d1d20;letter-spacing:-1px}.sp-bar b{color:#8a8a8a;font-weight:normal}
    .sp-future{opacity:.22}.sp-live{background:rgba(255,255,255,.09)}.sp-you{color:#8fb4ff}
    .sp-last{text-decoration:underline;text-decoration-color:#6b6b6b;text-underline-offset:3px}
    .sp-note{color:#bdbdbd;font-size:11.5px;white-space:nowrap}.sp-dot{color:#e5533d}.sp-pct{color:#e5533d}
    .sp-cut{border-top:1px solid #e5533d;margin:3px 0 3px 25ch}
    .sp-cursor{color:#e5533d;animation:ssblink 1s step-end infinite}@keyframes ssblink{50%{opacity:0}}
    .sp-empty{color:#5d5d5d;font-style:italic;white-space:normal}
    .sp-meta{color:#5d5d5d;font-size:11px;margin-top:10px;white-space:normal}
    </style>"""

    def passage_notes(story, bank):
        """Margin notes per passage: what the dials read in it (or, without readings, what was set)."""
        by = {d["name"]: d for d in bank}
        notes, i = {}, 0
        while i < len(story):
            j = i + 1
            while j < len(story) and story[j].get("press") is not None and story[j].get("press") == story[i].get("press"):
                j += 1
            group = story[i:j]
            reads = [e.get("read") for e in group if e.get("read")]
            items = []
            if reads:
                avg = {k: sum(r.get(k, 0.0) for r in reads) / len(reads) for k in reads[0] if k in by}
                for k, v in sorted(avg.items(), key=lambda kv: -abs(kv[1]))[:2]:
                    if abs(v) >= 0.25:
                        items.append(reading_label(by[k], v))
            elif group[0].get("vals") and group[0].get("mode") != "off":
                for k, v in sorted(group[0]["vals"].items(), key=lambda kv: -abs(kv[1]))[:2]:
                    if k in by:
                        items.append((f"{k}: set {v:+.2f}", None))
            if items:
                notes[i + 1] = items
            i = j
        return notes

    def spaceship_view(story, engine=None, bank=(), live="", status="", cut=None, width=64):
        cut = len(story) if cut is None else cut
        rows = wrap_rows(story, width, live)
        last_press = story[-1].get("press") if story else None
        notes = passage_notes(story, list(bank))
        first_row, last_row = {}, {}
        for r, row in enumerate(rows):
            for key, _t in row:
                if isinstance(key, int):
                    first_row.setdefault(key, r)
                    last_row[key] = r
        row_notes = {}
        for sent, items in sorted(notes.items()):
            r = first_row.get(sent, 0)
            for item in items:
                while r in row_notes:
                    r += 1
                row_notes[r] = item
        cut_row = last_row.get(cut) if 0 < cut < len(story) else (-1 if cut == 0 and story else None)
        html_rows = []
        if cut_row == -1:
            html_rows.append('<div class="sp-cut"></div>')
        for r, row in enumerate(rows):
            strength = max([entry_strength(story[k - 1]) for k, _t in row if isinstance(k, int)] or [0.0])
            filled = int(round(strength * 8))
            bar = "<b>" + "■" * filled + "</b>" + "■" * (8 - filled)
            frags = []
            for key, t in row:
                cls = []
                if key == "live":
                    cls.append("sp-live")
                else:
                    e = story[key - 1]
                    if key > cut:
                        cls.append("sp-future")
                    if e.get("by") == "you":
                        cls.append("sp-you")
                    if last_press is not None and e.get("press") == last_press and not live:
                        cls.append("sp-last")
                title = "" if key == "live" else f' title="{html.escape(entry_summary(key, story[key - 1]))}"'
                frags.append(f'<span class="{" ".join(cls)}"{title}>{html.escape(t)}</span>')
            if live and r == len(rows) - 1:
                frags.append('<span class="sp-cursor">▌</span>')
            note = ""
            if r in row_notes:
                label, pct = row_notes.pop(r)
                note = f'<span class="sp-dot">●</span> {html.escape(label)}' + (f' <span class="sp-pct">{pct}%</span>' if pct is not None else "")
            num = r + 1
            html_rows.append(
                f'<div class="sp-row"><span class="sp-num">{num if (num == 1 or num % 5 == 0) else ""}</span>'
                f'<span class="sp-bar">{bar}</span><span>{"".join(frags)}</span><span class="sp-note">{note}</span></div>'
            )
            if cut_row is not None and r == cut_row:
                html_rows.append('<div class="sp-cut"></div>')
        for r in sorted(row_notes):
            label, pct = row_notes[r]
            note = f'<span class="sp-dot">●</span> {html.escape(label)}' + (f' <span class="sp-pct">{pct}%</span>' if pct is not None else "")
            html_rows.append(f'<div class="sp-row"><span class="sp-num"></span><span class="sp-bar"></span><span></span><span class="sp-note">{note}</span></div>')
        if not rows:
            html_rows.append('<div class="sp-empty">Your story appears here. Type a premise, set the dials and press ✍ Write. The margin shows what the dials read in each passage.</div>')
        words = len(re.findall(r"\w+", story_text(story)))
        meta = [f"{len(story)} sentences · {words} words"]
        if engine is not None:
            meta.append(engine.model_id)
        if cut < len(story):
            meta.append(f"knob at {cut}: the faded part will be replaced when you write")
        if status:
            meta.append(status)
        return mo.Html(SPACE_CSS + '<div class="sp-pane">' + "".join(html_rows) + f'<div class="sp-meta">{html.escape(" · ".join(meta))}</div></div>')

    def read_sentences(engine, story, premise, bank, cfg, start=0):
        """How strongly each sentence (from `start` on) leans along each dial, read from the model's own activations."""
        if not story[start:] or not hasattr(engine, "readout"):
            return []
        text = story_text(story)
        prompt = engine.chat(WRITER_SYSTEM, user_message(premise, "", started=True), text)
        base = len(prompt) - len(text)
        spans, pos = [], base
        for e in story:
            spans.append((pos, pos + len(e["text"])))
            pos += len(e["text"])
        band = layer_band(engine.n_layers, cfg["band_lo"], cfg["band_hi"])
        layer = band[len(band) // 2] if band else engine.n_layers // 2
        names = [d["name"] for d in bank if d.get("kind") != "mix"]
        return engine.readout(prompt, spans[start:], names, layer, texts=[e["text"] for e in story[start:]])

    def two_column_view(t1, x1, t2, x2, note="", live=None):
        def col(t, x, lv):
            body = html.escape(x) if x else '<span class="ss-empty">…</span>'
            cur = '<span class="ss-cursor">▌</span>' if lv else ""
            return f'<div style="flex:1;min-width:0"><div class="ss-meta" style="margin:0 0 .3rem 0"><b>{html.escape(t)}</b></div><div class="ss-pane" style="min-height:5rem">{body}{cur}</div></div>'

        foot = f'<div class="ss-meta">{html.escape(note)}</div>' if note else ""
        return mo.Html(STORY_CSS + f'<div style="display:flex;gap:1rem">{col(t1, x1, live == 1)}{col(t2, x2, live == 2)}</div>' + foot)

    class StartProgress:
        """One progress bar for the whole start: download, load onto the GPU, measure, build dials.
        Each step has an expected duration; the bar and the time left follow the real progress."""

        STEPS = (
            ("download", "Downloading the model"),
            ("load", "Putting it on the GPU"),
            ("norms", "Measuring the activations"),
            ("dials", "Building the dials"),
        )

        def __init__(self, model_bytes=55e9):
            self.t0 = time.time()
            self.frac = {k: 0.0 for k, _ in self.STEPS}
            self.stage, self.note = "download", ""
            self.plan(model_bytes)

        def plan(self, model_bytes):
            gb = max(model_bytes, 1e9) / 1e9
            self.expect = {"download": gb / 0.5, "load": max(5.0, gb / 2.0), "norms": 3.0, "dials": max(4.0, 16.0 * (gb / 55.0) ** 0.5)}

        def update(self, stage, done, total, note=""):
            if stage == "plan":
                if done:
                    self.plan(done)
                return
            keys = [k for k, _ in self.STEPS]
            if stage not in keys:
                return
            for k in keys[: keys.index(stage)]:
                self.frac[k] = 1.0
            if total:
                self.frac[stage] = max(self.frac[stage], min(1.0, done / total))
            self.stage, self.note = stage, note

        def fraction(self):
            total = sum(self.expect.values())
            return sum(self.expect[k] * self.frac[k] for k in self.expect) / total

        def seconds_left(self):
            return sum(self.expect[k] * (1.0 - self.frac[k]) for k in self.expect)

        def step_number(self):
            return [k for k, _ in self.STEPS].index(self.stage) + 1

    def progress_view(tracker):
        pct = min(99, int(100 * tracker.fraction()))
        left = int(tracker.seconds_left())
        left_txt = f"about {left // 60} min {left % 60:02d} s left" if left >= 60 else f"about {max(left, 1)} s left"
        title = dict(tracker.STEPS)[tracker.stage]
        steps = " · ".join(
            ("✓ " if tracker.frac[k] >= 1.0 else ("▶ " if k == tracker.stage else "")) + label for k, label in tracker.STEPS
        )
        bar = (
            '<div style="height:10px;background:rgba(127,127,127,.2);border-radius:5px;overflow:hidden;margin:.35rem 0">'
            f'<div style="height:10px;width:{pct}%;background:#3b82f6;transition:width .8s"></div></div>'
        )
        return mo.Html(
            '<div style="font-family:system-ui;padding:.3rem 0">'
            f"<b>Getting the model ready · {pct} %</b> &nbsp;<span style='color:#888'>{left_txt}</span>{bar}"
            f"<small>Step {tracker.step_number()} of 4: {html.escape(title)}"
            + (f" · {html.escape(tracker.note)}" if tracker.note else "")
            + f"</small><br><small style='color:#888'>{html.escape(steps)}</small></div>"
        )

    def error_view(title, exc):
        import traceback

        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        return mo.callout(
            mo.vstack(
                [
                    mo.md(f"**{html.escape(title)}:** {html.escape(str(exc))[:600]}"),
                    mo.Html(
                        "<details><summary>details (copy these when you ask for help)</summary>"
                        f"<pre style='white-space:pre-wrap;font-size:.72rem'>{html.escape(tb)}</pre></details>"
                    ),
                ]
            ),
            kind="danger",
        )

    def engine_status(engine):
        if engine is None:
            return mo.callout(mo.md("No model loaded yet. Pick one and press **▶ Start model**."), kind="neutral")
        st = engine.stats
        bits = [f"**{engine.model_id}** is ready", f"{engine.n_layers} layers", f"{len(engine.units)} dials built"]
        if engine.kind == "real":
            bits.append(f"{st.get('gpu_gb', 0)} GB on the GPU")
            bits.append(f"download {st.get('download_s', 0)} s, load {st.get('load_s', 0)} s, dials {st.get('dials_s', 0)} s")
        return mo.callout(mo.md(" · ".join(bits)), kind="success")

    def load_engine(choice, bank, progress, env=None):
        if choice == "practice":
            engine = MockEngine()
        else:
            if env is not None and not (env.get("gpu") and env.get("cuda_ok")):
                raise RuntimeError("No working GPU in this notebook. Turn the GPU on (step 1 at the top) or choose Practice mode.")
            if env is not None and env.get("transformers") and not env.get("qwen35") and "qwen3.5" in choice.lower():
                raise RuntimeError(
                    f"transformers {env['transformers']} is too old for Qwen3.5. Open the packages panel, upgrade transformers to 5.3 or newer, then restart."
                )
            engine = SteerEngine(choice)
        engine.load(progress)
        progress("norms", 0, 1, "")
        engine.calibrate_norms()
        progress("norms", 1, 1, "")
        t0 = time.time()
        for i, spec in enumerate(bank):
            progress("dials", i, len(bank), spec["name"])
            engine.build_dial(spec)
        progress("dials", len(bank), len(bank), "")
        engine.stats["dials_s"] = round(time.time() - t0, 1)
        return engine

    def write_passage(engine, story, premise, bank, vals, cfg, mode, n_sent, on_live=None, seed=None, guard=None, allow_retry=True):
        """Write the next n_sent sentences. The coherence guard rewrites with less steering when needed."""
        guard = cfg["guard"] if guard is None else guard
        so_far = story_text(story)
        use_steer = mode in ("real", "both")
        instruction = style_instruction(vals, bank) if mode in ("instruction", "both") else ""
        prompt = engine.chat(WRITER_SYSTEM, user_message(premise, instruction, started=bool(so_far.strip())), so_far)
        band = layer_band(engine.n_layers, cfg["band_lo"], cfg["band_hi"])
        active = nonzero(vals)
        mults = [1.0, 0.6, 0.35] if (guard and allow_retry and use_steer and active) else [1.0]
        if seed is None:
            seed = cfg.get("seed") or random.randint(1, 2**31 - 1)
        attempts, status = [], ""
        for i, m in enumerate(mults):
            if use_steer:
                deltas, info = compose_deltas(vals, engine.units, engine.norm_ref, band, cfg["gain"] * m, cfg["push"], cfg["cap"])
            else:
                deltas, info = {}, {"strength": 0.0, "effective": 0.0, "capped": []}

            def live(text, _status=status):
                if on_live:
                    on_live(text, _status)

            res = engine.generate(
                prompt,
                deltas,
                cfg["keep_scale"],
                n_sent,
                cfg["temperature"],
                cfg["top_p"],
                seed,
                on_text=live,
                hint={"vals": vals, "strength": info["effective"]},
            )
            pieces, tail = split_complete(res["text"], res["finished"])
            if not pieces and tail.strip() and not res["interrupted"]:
                pieces = [tail]
            pieces = pieces[:n_sent]
            if pieces:
                pieces[0] = join_continuation(so_far, pieces[0])
            text = "".join(pieces)
            nll = engine.nll(prompt, res["ids"]) if guard else None
            ok, reasons = guard_verdict(nll, text, cfg["guard_threshold"]) if guard else (True, [])
            attempts.append({"mult": m, "pieces": pieces, "nll": nll, "ok": ok, "reasons": reasons, "res": res, "info": info})
            if ok or res["interrupted"] or i == len(mults) - 1:
                break
            status = f"coherence guard: {', '.join(reasons)} → easing the steering to {int(mults[i + 1] * 100)} % and rewriting"
            if on_live:
                on_live("", status)
        chosen = next((a for a in attempts if a["ok"]), None) or min(attempts, key=lambda a: a["nll"] if a["nll"] is not None else 99.0)
        if attempts[-1]["res"]["interrupted"]:
            chosen = attempts[-1]
        res = chosen["res"]
        g = {
            "on": bool(guard),
            "nll": round(chosen["nll"], 3) if chosen["nll"] is not None else None,
            "mult": chosen["mult"],
            "warn": bool(guard) and not chosen["ok"],
            "reasons": chosen["reasons"],
        }
        eff_gain = round(cfg["gain"] * chosen["mult"], 3) if use_steer else None
        entries = [make_entry(p, "model", mode, active if mode != "off" else {}, eff_gain, g) for p in chosen["pieces"]]
        press = time.time_ns()
        for e in entries:
            e["press"] = press
        tps = res["tokens"] / max(res["seconds"], 1e-6)
        summary = f"{len(entries)} sentence(s) · {res['tokens']} tokens in {res['seconds']:.1f} s ({tps:.1f}/s) · {MODE_LABELS[mode]}"
        if guard:
            summary += " · guard " + (f"{chosen['nll']:.2f}" if chosen["nll"] is not None else "–")
            if chosen["mult"] < 1.0:
                summary += f", eased to {int(chosen['mult'] * 100)} %"
            if g["warn"]:
                summary += " ⚠ " + "; ".join(chosen["reasons"])
        if chosen["info"].get("capped"):
            summary += " · push capped"
        if res["interrupted"]:
            summary += " · stopped early"
        return {"entries": entries, "attempts": attempts, "summary": summary, "interrupted": res["interrupted"], "seed": seed}

    def compare_pair(engine, story, premise, bank, vals, cfg, mode_a, mode_b, n_sent, on_live_a=None, on_live_b=None):
        seed = cfg.get("seed") or random.randint(1, 2**31 - 1)
        ra = write_passage(engine, story, premise, bank, vals, cfg, mode_a, n_sent, on_live=on_live_a, seed=seed)
        if ra["interrupted"]:
            return ra, None, seed
        rb = write_passage(engine, story, premise, bank, vals, cfg, mode_b, n_sent, on_live=on_live_b, seed=seed)
        return ra, rb, seed

    def calibrate_dial(engine, story, premise, bank, cfg, dial, strengths=(0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0), n_sent=2, on_row=None):
        """Same seed, one dial, several strengths at overall strength 1.0. Suggests the overall
        strength that keeps the slider's range (±2) inside the readable zone."""
        seed = cfg.get("seed") or random.randint(1, 2**31 - 1)
        c = {**cfg, "gain": 1.0}
        rows = []
        for s in strengths:
            r = write_passage(engine, story, premise, bank, {dial: s}, c, "real", n_sent, seed=seed, guard=True, allow_retry=False)
            a = r["attempts"][-1]
            row = {"s": s, "text": "".join(a["pieces"]), "nll": a["nll"], "ok": a["ok"], "reasons": a["reasons"], "capped": bool(a["info"].get("capped"))}
            rows.append(row)
            if on_row:
                on_row(row)
            if r["interrupted"]:
                break

        def limit(sign):
            best = 0.0
            for row in sorted((x for x in rows if x["s"] * sign > 0), key=lambda x: abs(x["s"])):
                if not row["ok"]:
                    break
                best = abs(row["s"])
            return best

        tested = {1: any(x["s"] > 0 for x in rows), -1: any(x["s"] < 0 for x in rows)}
        limits = [limit(sg) for sg in (1, -1) if tested[sg]] or [1.0]
        lim = min(limits)
        suggest = round(round(min(max(lim / 2.0, 0.25), 3.0) / 0.05) * 0.05, 2)
        return {"rows": rows, "limit": lim, "suggest": suggest, "dial": dial}

    def calibration_view(rows, res, dial, before):
        trs = []
        for r in rows:
            mark = "✓" if r["ok"] else "⚠ " + "; ".join(r["reasons"])
            nll = f"{r['nll']:.2f}" if r["nll"] is not None else "–"
            trs.append(
                f"<tr><td style='padding:3px 8px;white-space:nowrap'><b>{r['s']:+.1f}</b></td><td style='padding:3px 8px'>{nll}</td>"
                f"<td style='padding:3px 8px;white-space:nowrap'>{html.escape(mark)}</td><td style='padding:3px 8px'>{html.escape(r['text'].strip())}</td></tr>"
            )
        head = "<tr><th align=left>strength</th><th align=left>score</th><th align=left>guard</th><th align=left>text</th></tr>"
        out = [mo.Html(f"<table style='font-size:.85rem;border-collapse:collapse'>{head}{''.join(trs)}</table>")]
        if res is not None:
            out.append(
                mo.callout(
                    mo.md(
                        f"**{dial}** stays readable up to strength **{res['limit']:.1f}**. "
                        f"Overall strength set to **{res['suggest']:.2f}** (was {before:.2f}), so dial ±2 ≈ that limit. "
                        "Score = the plain model's surprise per word; lower reads more naturally."
                    ),
                    kind="success",
                )
            )
        return mo.vstack(out)

    def propose_dials(engine, story, premise, n):
        text = story_text(story).strip()
        if not text:
            raise ValueError("Write a few sentences first: the suggestions come from the story.")
        user = PROPOSE_PROMPT.format(story=text[-6000:], premise=(premise or "").strip() or "(none)", n=n)
        raw = engine.free_text(PROPOSE_SYSTEM, user, max_new=500, temperature=0.6)
        return parse_proposals(raw, n), raw

    def score_view(sc):
        if not sc or not sc.get("pairs"):
            return None
        lines = [f"* **{label}**: you kept A in {w} of {r} blind rounds" for label, (w, r) in sc["pairs"].items()]
        return mo.md("**Blind tally** (A = the left-hand choice when you started the round)\n" + "\n".join(lines))
    return (
        SPACE_CSS,
        STORY_CSS,
        StartProgress,
        calibrate_dial,
        calibration_view,
        compare_pair,
        engine_status,
        error_view,
        load_engine,
        passage_notes,
        progress_view,
        propose_dials,
        read_sentences,
        score_view,
        spaceship_view,
        story_view,
        two_column_view,
        write_passage,
    )


@app.cell(hide_code=True)
def _(BUILTIN_NAMES, BUILTIN_PRESETS, builtin_dials, new_score):
    get_engine, set_engine = mo.state(None)
    get_story, set_story = mo.state([])
    get_redo, set_redo = mo.state([])
    get_bank, set_bank = mo.state(builtin_dials())
    get_vals, set_vals = mo.state({n: 0.0 for n in BUILTIN_NAMES})
    get_pins, set_pins = mo.state([])
    get_presets, set_presets = mo.state(dict(BUILTIN_PRESETS))
    get_gain, set_gain = mo.state(1.0)
    get_cands, set_cands = mo.state(None)
    get_score, set_score = mo.state(new_score())
    get_props, set_props = mo.state([])
    get_note, set_note = mo.state("")
    get_auto, set_auto = mo.state(0)
    clicks = {}  # last handled click count per action button
    shown = {}  # last result of each action, shown again when its cell re-runs
    return (
        clicks,
        get_auto,
        get_bank,
        get_cands,
        get_engine,
        get_gain,
        get_note,
        get_pins,
        get_presets,
        get_props,
        get_redo,
        get_score,
        get_story,
        get_vals,
        set_auto,
        set_bank,
        set_cands,
        set_engine,
        set_gain,
        set_note,
        set_pins,
        set_presets,
        set_props,
        set_redo,
        set_score,
        set_story,
        set_vals,
        shown,
    )


if __name__ == "__main__":
    app.run()
