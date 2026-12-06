"""End-to-end: click through the whole notebook in practice mode, like a person would."""

import json

import pytest
from harness import Notebook, text_of


@pytest.fixture()
def nb():
    n = Notebook()
    n.G["MockEngine"].__init__.__defaults__ = (0,)  # no typing delay in tests
    n.click("load_btn")
    return n


def test_starts_cleanly_and_loads_practice():
    n = Notebook()
    assert n.state("engine") is None
    assert "No model loaded" in text_of(n.outputs[n.cell_reading("load_btn", "load_engine")])
    n.click("load_btn")
    e = n.state("engine")
    assert e.kind == "mock" and len(e.units) == 11
    assert "is ready" in text_of(n.outputs[n.cell_reading("load_btn", "load_engine")])


def test_write_stream_pin_preset_rewind_undo(nb):
    nb.set("premise", "A lighthouse keeper finds a letter from the future.")
    nb.set("dial_ui", 1.0, key="tension")
    assert nb.state("vals")["tension"] == 1.0
    write_cell = nb.cell_reading("write_btn", "write_passage")
    nb.click("write_btn")
    story = nb.state("story")
    assert len(story) == 3 and story[0]["vals"] == {"tension": 1.0} and story[0]["mode"] == "real"
    import marimo as fake

    assert len(fake.RT.streams.get(write_cell, [])) >= 3  # live writing pane updated while writing
    assert "3 sentences" in text_of(nb.outputs[write_cell])

    nb.set("pin_ui", True, key="tension")
    assert nb.state("pins") == ["tension"]
    nb.set("preset_dd", "Cosy")
    nb.click("preset_load_btn")
    vals = nb.state("vals")
    assert vals["tension"] == 1.0 and vals["tone"] == 0.9 and vals["pace"] == -0.4 and vals["humour"] == 0.0
    # the sidebar sliders were rebuilt with the preset values
    assert nb.el("dial_ui", "tone").value == 0.9

    nb.set("mode_radio", "Instruction only (prompt)")
    nb.click("write_btn")
    story = nb.state("story")
    assert len(story) == 6 and story[3]["mode"] == "instruction"

    assert nb.el("knob").value == 6 and nb.el("knob").stop == 6
    nb.set("knob", 3)
    nb.click("rewind_btn")
    assert len(nb.state("story")) == 3 and len(nb.state("redo")) == 6
    vals = nb.state("vals")
    assert vals["tension"] == 1.0 and vals["tone"] == 0.0  # restored to sentence 3's dials (tension pinned)
    assert nb.el("knob").value == 3 and nb.el("knob").stop == 3  # knob rebuilt for the shorter story
    nb.click("undo_btn")
    assert len(nb.state("story")) == 6 and len(nb.state("redo")) == 3

    nb.click("reset_btn")
    vals = nb.state("vals")
    assert vals["tension"] == 1.0 and all(v == 0.0 for k, v in vals.items() if k != "tension")


def test_add_own_text_and_new_story(nb):
    nb.set("own_text", "It was a dark night. Nobody came")
    nb.click("add_btn")
    story = nb.state("story")
    assert [e["by"] for e in story] == ["you", "you"]
    nb.click("clear_btn")
    assert nb.state("story") == [] and len(nb.state("redo")) == 2
    nb.click("undo_btn")
    assert len(nb.state("story")) == 2


def test_guard_eases_in_notebook(nb):
    nb.set("gain_ui", 3.0)
    assert nb.state("gain") == 3.0 and nb.G["cfg"]["gain"] == 3.0
    nb.set("dial_ui", 2.0, key="tension")
    nb.click("write_btn")
    e = nb.state("story")[0]
    assert e["guard"]["mult"] == 0.35 and not e["guard"]["warn"]
    assert "eased to 35 %" in nb.state("note")


def test_compare_blind_and_keep(nb):
    nb.set("dial_ui", 1.0, key="darkness")
    nb.click("cmp_btn")
    c = nb.state("cands")
    assert c and c["blind"] and c["picked"] is None and len(c["a"]) == 3
    display = text_of(nb.outputs[nb.cell_reading("keep1_btn", "get_cands")])
    assert "Version 1" in display and "real steering" not in display  # hidden while blind
    nb.click("keep1_btn")
    c = nb.state("cands")
    assert c["picked"] == 1
    assert len(nb.state("story")) == 3
    pairs = nb.state("score")["pairs"]
    assert pairs == {"real steering vs plain model": [1 if not c["swap"] else 0, 1]}
    display = text_of(nb.outputs[nb.cell_reading("keep1_btn", "get_cands")])
    assert "real steering" in display and "Blind tally" in display  # revealed after the pick
    nb.click("keep2_btn")  # second pick ignored
    assert len(nb.state("story")) == 3


def test_compare_stale_after_story_changed(nb):
    nb.set("blind_sw", False)
    nb.click("cmp_btn")
    nb.click("write_btn")
    nb.click("keep2_btn")
    assert nb.state("cands")["picked"] == -1 and len(nb.state("story")) == 3


def test_make_words_passages_and_mix(nb):
    nb.set("dial_name", "dread")
    nb.set("left_word", "safe")
    nb.set("right_word", "dread")
    nb.click("make_btn")
    names = [d["name"] for d in nb.state("bank")]
    assert "dread" in names and nb.state("vals")["dread"] == 0.0
    assert "dread" in nb.G["dial_ui"].elements  # new slider in the sidebar
    nb.set("left_text", "The kitchen was bright and the radio played softly while the kettle sang and the cat slept.")
    nb.set("right_text", "The kitchen was dim and the radio hissed with static while the kettle shrieked and the cat stared.")
    nb.set("dial_name", "kitchen")
    nb.click("make_btn")
    spec = [d for d in nb.state("bank") if d["name"] == "kitchen"][0]
    assert spec["kind"] == "passages"
    nb.set("pin_ui", True, key="tension")
    nb.set("dial_ui", 1.0, key="tension")
    nb.set("dial_ui", 0.5, key="dread")
    nb.set("mix_name", "my noir")
    nb.click("mix_btn")
    vals = nb.state("vals")
    assert "my noir" in nb.state("engine").units
    assert vals["dread"] == 0.0 and vals["tension"] == 1.0 and 0.5 < vals["my noir"] <= 2.0


def test_mix_needs_two_dials(nb):
    nb.set("dial_ui", 1.0, key="tension")
    nb.click("mix_btn")
    out = text_of(nb.outputs[nb.cell_reading("mix_btn", "mix_spec")])
    assert "at least two dials" in out


def test_suggest_and_make(nb):
    nb.click("suggest_btn")
    assert "Write a few sentences first" in text_of(nb.outputs[nb.cell_reading("suggest_btn", "propose_dials")])
    nb.click("write_btn")
    nb.click("suggest_btn")
    props = nb.state("props")
    assert len(props) == 4
    nb.set("prop_pick", None)  # no-op change to make sure the array is wired
    nb.el("prop_pick")[1]._value = False
    nb.click("prop_make_btn")
    names = [d["name"] for d in nb.state("bank")]
    assert "safe–haunted" in names and "trusting–suspicious" not in names and "hopeful–doomed" in names
    assert nb.state("props") == []


def test_calibrate_sets_overall_strength(nb):
    nb.set("gain_ui", 2.5)
    nb.click("cal_btn")
    assert nb.state("gain") == 1.0
    assert nb.el("gain_ui").value == 1.0  # the slider shows the new value
    assert "readable up to strength" in text_of(nb.outputs[nb.cell_reading("cal_btn", "calibrate_dial")])


def test_export_then_import_into_fresh_notebook(nb):
    nb.set("dial_name", "dread")
    nb.set("left_word", "safe")
    nb.set("right_word", "dread")
    nb.click("make_btn")
    nb.set("dial_ui", 0.7, key="dread")
    nb.set("pin_ui", True, key="dread")
    nb.click("write_btn")
    nb.set("preset_name", "Mine")
    nb.click("preset_save_btn")
    assert "Mine" in nb.state("presets") and "Mine" in nb.el("preset_dd").options
    export = nb.outputs[nb.cell_reading("export_story_json", "get_story")]
    files = {}

    def walk(o):
        if getattr(o, "typ", None) == "download":
            files[o.kw["filename"]] = o.value
        for x in (o.value if isinstance(getattr(o, "value", None), list) else []):
            walk(x)

    walk(export)
    assert set(files) == {"story.md", "steer-studio-session.json", "steer-studio-dials.json", "steer-studio-presets.json"}
    session = files["steer-studio-session.json"]
    assert json.loads(session)["model"] == "practice"

    fresh = Notebook()
    fresh.G["MockEngine"].__init__.__defaults__ = (0,)
    fresh.set("import_file", [("s.json", session)])
    fresh.click("import_btn")
    assert len(fresh.state("story")) == 3
    assert "dread" in [d["name"] for d in fresh.state("bank")]
    assert fresh.state("vals")["dread"] == 0.7 and fresh.state("pins") == ["dread"]
    assert "Mine" in fresh.state("presets")
    assert "built when you load a model" in text_of(fresh.outputs[fresh.cell_reading("import_btn", "parse_import")])
    fresh.click("load_btn")
    assert "dread" in fresh.state("engine").units


def test_buttons_without_model_warn():
    n = Notebook()
    for btn, fn in [("write_btn", "write_passage"), ("cmp_btn", "compare_pair"), ("cal_btn", "calibrate_dial")]:
        n.click(btn)
        assert "Load a model first" in text_of(n.outputs[n.cell_reading(btn, fn)])


def test_delete_preset_and_reload_keeps_engine(nb):
    nb.set("preset_dd", "Noir")
    nb.click("preset_del_btn")
    assert "Noir" not in nb.state("presets") and "Noir" not in nb.el("preset_dd").options
    eng = nb.state("engine")
    nb.set("model_dd", list(nb.el("model_dd").options)[2])  # touching the picker must not drop the model
    assert nb.state("engine") is eng


def test_rebuilt_buttons_still_work_on_second_click(nb):
    nb.click("cal_btn")
    nb.set("dial_name", "dread")
    nb.set("left_word", "safe")
    nb.set("right_word", "dread")
    nb.click("make_btn")  # bank changes: the dial picker is rebuilt
    nb.set("gain_ui", 2.0)
    nb.click("cal_btn")
    assert nb.state("gain") == 1.0
    nb.click("write_btn")
    for _round in range(2):
        nb.click("suggest_btn")
        assert len(nb.state("props")) == 4
        nb.click("prop_make_btn")
        assert nb.state("props") == []
    assert "New dials in the sidebar" in text_of(nb.outputs[nb.cell_reading("prop_make_btn", "words_spec")])


def test_action_does_not_repeat_when_its_inputs_change(nb):
    nb.click("write_btn")
    assert len(nb.state("story")) == 3
    nb.set("temp_ui", 0.5)  # write cell re-runs (cfg changed) but must not write again
    nb.set("dial_ui", 0.3, key="mood")
    assert len(nb.state("story")) == 3
    nb.click("cal_btn")
    gain = nb.state("gain")
    nb.set("push_ui", 0.7)  # calibrate cell re-runs through cfg: no second calibration
    assert nb.state("gain") == gain
    assert "readable up to strength" in text_of(nb.outputs[nb.cell_reading("cal_btn", "calibrate_dial")])


def test_calibrate_uses_the_chosen_dial(nb):
    nb.set("cal_dd", "mood")
    nb.click("cal_btn")
    out = text_of(nb.outputs[nb.cell_reading("cal_btn", "calibrate_dial")])
    assert "**mood** stays readable" in out


def test_start_twice_keeps_the_loaded_model(nb):
    eng = nb.state("engine")
    nb.click("load_btn")
    assert nb.state("engine") is eng
    assert "Already loaded" in text_of(nb.outputs[nb.cell_reading("load_btn", "load_engine")])


def test_time_knob_then_write_replaces_the_future(nb):
    nb.click("write_btn")
    first = [e["text"] for e in nb.state("story")]
    nb.set("knob", 1)
    pane = text_of(nb.outputs[nb.cell_reading("write_btn", "write_passage")])
    assert ("sp-future" in pane or "ss-future" in pane) and "will be replaced" in pane
    nb.click("write_btn")
    story = nb.state("story")
    assert len(story) == 4 and story[0]["text"] == first[0]
    assert [e["text"] for e in nb.state("redo")] == first
    nb.click("undo_btn")
    assert [e["text"] for e in nb.state("story")] == first


def test_autostart_loads_once():
    n = Notebook()
    n.G["MockEngine"].__init__.__defaults__ = (0,)
    assert n.state("engine") is None  # no GPU in tests: switch starts off
    n.set("model_dd", list(n.el("model_dd").options)[-1])  # practice
    n.set("auto_sw", True)
    eng = n.state("engine")
    assert eng is not None and eng.kind == "mock"
    out = text_of(n.outputs[n.cell_reading("load_btn", "load_engine")])
    assert "is ready" in out
    n.set("auto_sw", False)
    n.set("auto_sw", True)
    assert n.state("engine") is eng  # fired once per session only


def test_compare_keep_can_be_undone(nb):
    nb.click("write_btn")
    before = [e["text"] for e in nb.state("story")]
    nb.set("blind_sw", False)
    nb.click("cmp_btn")
    nb.click("keep1_btn")
    assert len(nb.state("story")) == 6
    nb.click("undo_btn")
    assert [e["text"] for e in nb.state("story")] == before


def test_spaceship_view_shows_readings_after_write(nb):
    nb.set("dial_ui", 1.5, key="tension")
    nb.click("write_btn")
    story = nb.state("story")
    assert all("read" in e for e in story) and all(e["press"] == story[0]["press"] for e in story)
    pane = text_of(nb.outputs[nb.cell_reading("write_btn", "write_passage")])
    assert "sp-pane" in pane and "sp-note" in pane
    nb.set("view_sw", False)
    pane = text_of(nb.outputs[nb.cell_reading("write_btn", "write_passage")])
    assert "ss-pane" in pane and "sp-pane" not in pane


def test_check_button_runs_every_step_and_touches_nothing(nb):
    nb.set("dial_ui", 0.5, key="mood")
    nb.click("write_btn")
    story = [e["text"] for e in nb.state("story")]
    bank = [d["name"] for d in nb.state("bank")]
    vals = dict(nb.state("vals"))
    units = set(nb.state("engine").units)
    nb.click("check_btn")
    out = text_of(nb.outputs[nb.cell_reading("check_btn", "run_checks")])
    assert "12 of 12 passed" in out, out[:3000]
    assert '"format": "steer-studio.check.v1"' in out  # the downloadable report
    assert [e["text"] for e in nb.state("story")] == story
    assert [d["name"] for d in nb.state("bank")] == bank
    assert nb.state("vals") == vals
    assert set(nb.state("engine").units) == units  # scratch dials removed again
    nb.set("dial_ui", 1.0, key="tension")  # another input changes: the check does not run again
    assert "12 of 12 passed" in text_of(nb.outputs[nb.cell_reading("check_btn", "run_checks")])


def test_check_button_without_model_warns():
    n = Notebook()
    n.click("check_btn")
    assert "Start the model first" in text_of(n.outputs[n.cell_reading("check_btn", "run_checks")])
