"""Unit tests of the notebook's pure logic and steering math (numpy stands in for torch)."""

import json

import numpy as np
import pytest
from harness import Notebook

NB = Notebook()
G = NB.G


# ------------------------------------------------------------------ sentences
@pytest.mark.parametrize(
    "text,final,expected",
    [
        ("He left. She stayed. Then", False, ["He left.", " She stayed."]),
        ('"Run!" she said. They ran. And', False, ['"Run!" she said.', " They ran."]),
        ("Mr. Smith waited. Nobody came. Then", False, ["Mr. Smith waited.", " Nobody came."]),
        ("J. K. wrote it. Fine. X", False, ["J. K. wrote it.", " Fine."]),
        ("One.\n\nTwo. Thr", False, ["One.", "\n\nTwo."]),
        ("It ended.", False, []),
        ("It ended.", True, ["It ended."]),
        ("No terminator at all", True, ["No terminator at all"]),
        ("他走了。她留下了。然后", False, ["他走了。", "她留下了。"]),
        ("او رفت. او ماند. و", False, ["او رفت.", " او ماند."]),
        ('She whispered, "Go." Then silence. The', False, ['She whispered, "Go."', " Then silence."]),
        ("Wait... what? No! Yes", False, ["Wait... what?", " No!"]),
    ],
)
def test_split_complete(text, final, expected):
    pieces, _tail = G["split_complete"](text, final)
    assert pieces == expected


def test_sentence_ends_counts_only_started_next_sentence():
    se = G["sentence_ends"]
    assert len(se("He left.")) == 0
    assert len(se("He left. S")) == 1
    assert len(se("He left. she")) == 0  # lowercase: not a new sentence


def test_user_entries_join_with_space():
    story = [G["make_entry"]("It was late.", "model")]
    out = G["user_entries"]("She knocked. Nobody answered", story)
    assert [e["text"] for e in out] == [" She knocked.", " Nobody answered"]
    assert all(e["by"] == "you" for e in out)
    assert G["user_entries"]("   ", story) == []


def test_clean_generated_and_think():
    assert G["clean_generated"]("<think></think>Hello<|im_end|>") == "Hello"
    fix = G["fix_think"]
    base = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    assert fix(base, True).endswith("<think>\n\n</think>\n\n")
    assert fix(base + "<think>\n", True).endswith("</think>\n\n")
    done = base + "<think>\n\n</think>\n\n"
    assert fix(done, True) == done
    assert fix(base, False) == base


# ------------------------------------------------------------------ instructions and specs
def test_style_instruction():
    bank = G["builtin_dials"]()
    s = G["style_instruction"]({"tension": 1.2, "tone": -0.3, "mood": 0.05}, bank)
    assert "strongly tense and suspenseful" in s and "slightly cold" in s and "joyful" not in s
    assert G["style_instruction"]({}, bank) == ""


def test_specs():
    w = G["words_spec"]("", "safe", "dread")
    assert w["name"] == "safe–dread" and w["right_desc"] == "extremely dread"
    with pytest.raises(ValueError):
        G["words_spec"]("x", "same", "Same")
    with pytest.raises(ValueError):
        G["passages_spec"]("x", "too short", "also short")
    lt = "The room was quiet and the tea was warm and everything sat where it always sat by the window."
    rt = "The room was silent and the tea had gone cold and nothing sat where it should by the window."
    p = G["spec_from_inputs"]("", "", "", lt, rt)
    assert p["kind"] == "passages" and p["name"] == "my style"
    pos, neg = G["contrast_prompts"](p)
    assert len(pos) >= 3 and pos[-1][1] == rt and neg[-1][1] == lt
    pos, neg = G["contrast_prompts"](w)
    assert len(pos) == len(neg) == 32
    assert "extremely dread" in pos[0][0] and "extremely safe" in neg[0][0]
    assert pos[0][1] == neg[0][1]


def test_mix_spec():
    bank = G["builtin_dials"]()
    m = G["mix_spec"]("", {"tension": 0.8, "darkness": 0.5}, bank)
    assert m["kind"] == "mix" and m["parts"] == {"tension": 0.8, "darkness": 0.5}
    assert m["name"].startswith("mix:")


def test_apply_preset_respects_pins():
    names = ["a", "b", "c"]
    out = G["apply_preset"]({"a": 1.0, "b": 0.5, "c": -1}, ["a"], {"b": 0.2}, names)
    assert out == {"a": 1.0, "b": 0.2, "c": 0.0}


def test_parse_proposals():
    raw = 'Sure! [{"left": "safe", "right": "haunted", "why": "x"}, {"left": "safe", "right": "haunted"}, {"left": "a b c d", "right": "z"}]'
    assert G["parse_proposals"](raw, 4) == [{"left": "safe", "right": "haunted", "why": "x"}]
    assert G["parse_proposals"]("1. calm / tense\n2. hopeful vs doomed", 4)[1]["right"] == "doomed"


# ------------------------------------------------------------------ steering math
def units_for(names, layers=10, dim=8, seed=0):
    rs = np.random.RandomState(seed)
    out = {}
    for n in names:
        out[n] = {}
        for i in range(layers):
            v = rs.randn(dim)
            out[n][i] = v / np.linalg.norm(v)
    return out


def test_layer_band():
    lb = G["layer_band"]
    assert lb(64, 0.30, 0.65) == list(range(19, 42))
    assert lb(32, 0.30, 0.65) == list(range(10, 21))
    assert lb(10, 0.9, 0.9) == [9]
    assert lb(0, 0.3, 0.6) == []


def test_compose_deltas_scale_and_cap():
    cd = G["compose_deltas"]
    units = units_for(["a", "b"])
    norm = {i: 10.0 + i for i in range(10)}
    band = [2, 3, 4, 5]
    d, info = cd({"a": 1.0}, units, norm, band, gain=1.0, push=0.4, cap=4.0)
    assert sorted(d) == band
    for i in band:  # |delta| = v * gain * push / n * norm
        assert np.linalg.norm(d[i]) == pytest.approx(1.0 * 0.4 / 4 * norm[i])
        assert np.allclose(d[i] / np.linalg.norm(d[i]), units["a"][i])
    d2, _ = cd({"a": -2.0}, units, norm, band, gain=1.5, push=0.4, cap=4.0)
    assert np.linalg.norm(d2[3]) == pytest.approx(3.0 * 0.1 * norm[3])
    assert np.allclose(d2[3] / np.linalg.norm(d2[3]), -units["a"][3])
    d3, info3 = cd({"a": 2.0}, units, norm, band, gain=3.0, push=0.4, cap=4.0)  # 6 > cap 4
    assert np.linalg.norm(d3[3]) == pytest.approx(4.0 * 0.1 * norm[3])
    assert info3["capped"] == band and info3["strength"] == pytest.approx(6.0) and info3["effective"] == pytest.approx(4.0)
    both, _ = cd({"a": 1.0, "b": 1.0}, units, norm, band, 1.0, 0.4, 8.0)
    expect = (units["a"][3] + units["b"][3]) * 0.1 * norm[3]
    assert np.allclose(both[3], expect)
    none, info0 = cd({"a": 0.0, "zzz": 1.0}, units, norm, band, 1.0, 0.4, 4.0)
    assert none == {} and info0["strength"] == 0.0


def test_mix_units():
    units = units_for(["a", "b"])
    mixed, scale = G["mix_units"]({"a": 1.0, "b": -0.5}, units)
    for i in range(10):
        assert np.linalg.norm(mixed[i]) == pytest.approx(1.0)
    raw = units["a"][4] - 0.5 * units["b"][4]
    assert np.allclose(mixed[4], raw / np.linalg.norm(raw))
    assert 0.5 < scale < 1.5
    with pytest.raises(ValueError):
        G["mix_units"]({"nope": 1.0}, units)


def test_guard():
    gv = G["guard_verdict"]
    ok, r = gv(3.0, "The night was long and quiet.", 5.0)
    assert ok and r == []
    ok, r = gv(6.2, "The night was long.", 5.0)
    assert not ok and "hard to read" in r[0]
    ok, r = gv(None, "the the the the the the night", 5.0)
    assert not ok and r == ["repeats itself"]
    ok, r = gv(None, "a b c d e f g h a b c d e f g h a b c d", 5.0)
    assert not ok
    ok, r = gv(None, "@@## %%^^ ~~~ $$$", 5.0)
    assert not ok and "odd characters" in r
    ok, r = gv(None, "  ", 5.0)
    assert not ok and r == ["wrote nothing usable"]


# ------------------------------------------------------------------ export / import
def test_export_import_roundtrip():
    bank = G["builtin_dials"]() + [G["words_spec"]("dread", "safe", "dread")]
    story = [G["make_entry"]("One.", "model", "real", {"tension": 1.0}, 1.0, {"on": True}), G["make_entry"](" Two.", "you")]
    presets = {**G["BUILTIN_PRESETS"], "Mine": {"tension": 0.5}}
    js = G["export_story_json"](story, "p", bank, {"tension": 1.0, "tone": 0.0}, ["tension"], presets, "Qwen/x", {"gain": 1.0})
    obj = json.loads(js)
    assert obj["dials"]["custom"][0]["name"] == "dread" and list(obj["presets"]) == ["Mine"]
    imp = G["parse_import"](js)
    assert imp["kind"] == "session" and [e["text"] for e in imp["story"]] == ["One.", " Two."]
    assert imp["values"] == {"tension": 1.0} and imp["pins"] == ["tension"]
    assert imp["dials"][0]["kind"] == "words" and imp["presets"] == {"Mine": {"tension": 0.5}}
    assert G["parse_import"](G["export_dials_json"](bank))["dials"][0]["name"] == "dread"
    assert G["parse_import"](G["export_presets_json"](presets))["presets"] == {"Mine": {"tension": 0.5}}
    with pytest.raises(ValueError):
        G["parse_import"]('{"hello": 1}')
    assert G["export_story_md"](story, "A premise") == "_Premise: A premise_\n\nOne. Two.\n"


# ------------------------------------------------------------------ orchestration with fake engines
CFG = {
    "gain": 1.0,
    "guard": True,
    "guard_threshold": 5.0,
    "band_lo": 0.3,
    "band_hi": 0.65,
    "push": 0.5,
    "cap": 4.0,
    "keep_scale": True,
    "top_p": 0.9,
    "seed": 0,
    "numbers": True,
    "temperature": 0.8,
}


def mock(**kw):
    e = G["MockEngine"](delay=0)
    e.load()
    e.calibrate_norms()
    for spec in G["builtin_dials"]():
        e.build_dial(spec)
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def test_write_passage_basic_and_modes():
    e = mock()
    lives = []
    r = G["write_passage"](e, [], "", G["builtin_dials"](), {"tension": 1.0}, CFG, "real", 3, on_live=lambda t, s: lives.append(t))
    assert len(r["entries"]) == 3 and r["entries"][0]["vals"] == {"tension": 1.0} and r["entries"][0]["gain"] == 1.0
    assert lives and r["entries"][0]["guard"]["nll"] == pytest.approx(0.7 + 0.6)
    r2 = G["write_passage"](e, r["entries"], "", G["builtin_dials"](), {"tension": 1.0}, CFG, "off", 2)
    assert r2["entries"][0]["vals"] == {} and r2["entries"][0]["gain"] is None
    assert r2["entries"][0]["text"].startswith(" ")


def test_write_passage_guard_eases_strength():
    e = mock()
    cfg = {**CFG, "gain": 3.0}
    r = G["write_passage"](e, [], "", G["builtin_dials"](), {"tension": 2.0}, cfg, "real", 2)
    mults = [a["mult"] for a in r["attempts"]]
    assert mults == [1.0, 0.6, 0.35]
    g = r["entries"][0]["guard"]
    assert g["mult"] == 0.35 and not g["warn"] and r["entries"][0]["gain"] == pytest.approx(1.05)
    assert "eased to 35 %" in r["summary"]
    r_off = G["write_passage"](e, [], "", G["builtin_dials"](), {"tension": 2.0}, {**cfg, "guard": False}, "real", 2)
    assert len(r_off["attempts"]) == 1


def test_write_passage_interrupt_keeps_complete_sentences():
    class Interrupting(G["MockEngine"]):
        def generate(self, prompt, deltas=None, keep_scale=True, n_sent=3, temperature=0.8, top_p=0.9, seed=None, on_text=None, max_new=None, hint=None):
            return {"text": " First one. Second one. Thi", "ids": None, "finished": False, "interrupted": True, "seconds": 0.1, "tokens": 6}

    e = Interrupting(delay=0)
    e.load(), e.calibrate_norms()
    r = G["write_passage"](e, [], "", G["builtin_dials"](), {}, CFG, "real", 4)
    assert [x["text"] for x in r["entries"]] == [" First one.", " Second one."]
    assert r["interrupted"] and "stopped early" in r["summary"]


def test_calibrate_suggestion():
    e = mock()
    res = G["calibrate_dial"](e, [], "", G["builtin_dials"](), CFG, "tension")
    by = {r["s"]: r["ok"] for r in res["rows"]}
    assert by[2.0] and by[-2.0] and not by[3.0]
    assert res["limit"] == 2.0 and res["suggest"] == 1.0


def test_propose_dials():
    e = mock()
    with pytest.raises(ValueError):
        G["propose_dials"](e, [], "", 4)
    props, raw = G["propose_dials"](e, [G["make_entry"]("A story.", "you")], "", 3)
    assert len(props) == 3 and props[0] == {"left": "safe", "right": "haunted", "why": "the house could turn either way"}


def test_steer_engine_chat_fallback():
    class Tok:
        def apply_chat_template(self, *a, **k):
            raise ValueError("no template")

    se = G["SteerEngine"]("x")
    se.tok, se.has_think = Tok(), True
    p = se.chat("SYS", "USER", "Once upon")
    assert p == G["chatml"]("SYS", "USER") + "<think>\n\n</think>\n\nOnce upon"


def test_ui_make_drops_unknown_options():
    def ctor(label="", value=None):
        return (label, value)

    assert G["ui_make"](ctor, label="x", value=1, rows=3, inline=True) == ("x", 1)
    with pytest.raises(TypeError):
        G["ui_make"](ctor, nonsense=1)


def test_start_progress_tracker():
    sp = G["StartProgress"](55e9)
    seen = []
    sp.update("download", 0, 0, "checking")
    seen.append((sp.fraction(), sp.seconds_left()))
    for done in (10e9, 30e9, 55e9):
        sp.update("download", done, 55e9, "x")
        seen.append((sp.fraction(), sp.seconds_left()))
    sp.update("plan", 55.6e9, 0)
    sp.update("load", 10, 27.5)
    seen.append((sp.fraction(), sp.seconds_left()))
    assert sp.step_number() == 2 and sp.frac["download"] == 1.0
    sp.update("norms", 1, 1)
    sp.update("dials", 5, 11, "mood")
    seen.append((sp.fraction(), sp.seconds_left()))
    sp.update("dials", 11, 11)
    fr = [a for a, _ in seen] + [sp.fraction()]
    left = [b for _, b in seen] + [sp.seconds_left()]
    assert fr == sorted(fr) and left == sorted(left, reverse=True)
    assert sp.fraction() == pytest.approx(1.0) and sp.seconds_left() == pytest.approx(0.0)
    assert 150 < G["StartProgress"](55e9).seconds_left() < 170  # about 3 minutes expected for the 27B
    cached = G["StartProgress"](19e9)
    cached.update("load", 1, 10)
    assert cached.frac["download"] == 1.0 and cached.step_number() == 2
    html_out = G["progress_view"](sp).value
    assert "Step 4 of 4" in html_out and "✓ Downloading the model" in html_out


def test_shared_model_loads_once_for_many_sessions():
    import sys
    import threading as th
    import time as tm

    sys.modules.pop("_steer_studio_shared", None)
    calls, results = [], []

    def factory():
        calls.append(1)
        tm.sleep(0.3)
        return object()

    seen = []
    workers = [th.Thread(target=lambda: results.append(G["shared_model"](("m", "bf16"), factory, lambda *a: seen.append(a), 1.0))) for _ in range(3)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert len(calls) == 1 and len(results) == 3 and len({id(r) for r in results}) == 1
    assert seen and seen[0][0] == "load"
    assert G["shared_model"](("m", "bf16"), factory) is results[0] and len(calls) == 1  # later sessions reuse it
    G["release_model"](("m", "bf16"))
    assert ("m", "bf16") not in G["registry"]().models

    def broken():
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError):
        G["shared_model"](("x", "bf16"), broken)
    assert ("x", "bf16") not in G["registry"]().models  # a failed load does not block the next try
    assert "Shutdown notebook" in G["GPU_FULL_HELP"].format(free=0.05, need=55.6)


def test_wrap_rows_and_labels():
    story = [G["make_entry"]("One two three four five six seven.", "model"), G["make_entry"]("\n\nEight nine.", "you")]
    rows = G["wrap_rows"](story, width=12, live=" ten")
    flat = ["".join(t for _k, t in r) for r in rows]
    assert flat == ["One two", "three four", "five six", "seven.", "", "Eight nine.", "ten"]
    assert all(len(x) <= 12 for x in flat)
    assert rows[-1] == [("live", "ten")] and rows[5] == [(2, "Eight nine.")]
    spec = G["builtin_dials"]()[1]  # tension calm/tense
    assert G["reading_label"](spec, -0.85) == ("tension: very calm", 85)
    assert G["reading_label"](spec, 0.3) == ("tension: slightly tense", 30)
    assert G["reading_label"](spec, 1.4)[1] == 99


def test_spaceship_view_notes_gutter_and_cut():
    bank = G["builtin_dials"]()
    e1 = G["make_entry"]("Run.", "model", "real", {"tension": 2.0}, 1.5, {"on": True})
    e2 = G["make_entry"](" They waited.", "model", "real", {"tension": 2.0}, 1.5, {"on": True})
    e3 = G["make_entry"](" Snow fell softly on the sleeping village, and all was well.", "model", "off", {}, None, {"on": True})
    e1["press"] = e2["press"] = 1
    e3["press"] = 2
    e1["read"], e2["read"] = {"tension": 0.9, "pace": 0.6, "mood": 0.1}, {"tension": 0.7, "pace": 0.2}
    e3["read"] = {"tension": -0.8, "darkness": -0.6}
    notes = G["passage_notes"]([e1, e2, e3], bank)
    assert notes[1] == [("tension: very tense", 80), ("pace: fast", 40)]
    assert notes[3][0] == ("tension: very calm", 80)
    html_out = G["spaceship_view"]([e1, e2, e3], None, bank, cut=2).value
    assert "sp-cut" in html_out and "sp-future" in html_out and "very tense" in html_out and "very calm" in html_out
    assert "<b>■■■■■■■■</b>" in html_out  # full gutter bar for the strongly steered lines
    live_out = G["spaceship_view"]([e1], None, bank, live=" And then").value
    assert "sp-live" in live_out and "sp-cursor" in live_out
    assert "Your story appears here" in G["spaceship_view"]([], None, bank).value


def test_token_ranges_cover_each_sentence():
    import re as _re

    class Tok:
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            toks = [(m.start(), m.end()) for m in _re.finditer(r"<[^>]*>|\s*[^\s<]+", text)]
            return {"input_ids": list(range(len(toks))), "offset_mapping": toks}

    se = G["SteerEngine"]("x")
    se.tok = Tok()
    head = "<sys>Write.</sys>"
    story = ["It was late.", " She knocked twice.", "\n\nNobody came."]
    text = head + "".join(story)
    spans, pos = [], len(head)
    for t in story:
        spans.append((pos, pos + len(t)))
        pos += len(t)
    ids, ranges = se._token_ranges(text, spans)
    toks = se.tok(text)["offset_mapping"]
    pieces = ["".join(text[a:b] for a, b in toks[i:j]).strip() for i, j in ranges]
    assert pieces == ["It was late.", "She knocked twice.", "Nobody came."]
