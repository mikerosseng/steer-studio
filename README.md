# Steer Studio

A [marimo](https://marimo.io) notebook for [molab](https://molab.marimo.io): write a story with a strong open model (Qwen3.5-27B by default) while you steer **how** it writes by pushing on the model's own activations, not just by asking it.

Everything runs inside the marimo editor: no server, no tunnel, no outside interface, no secrets.

## Use it

1. Open the notebook in molab and **fork it** into your own workspace.
2. Turn on the GPU in your copy: the specs button at the top (*4 CPU · 32 GiB*) → *GPU* → **RTX Pro 6000 (Blackwell)** → **Apply and restart**, then press ▶ (run all) once.
3. **Share → App** and copy the link. From now on open that link, in **one** tab: the model starts by itself, and one bar shows the download (about 55 GB the first time), the load and the dials (about 3 minutes for the 27B).
4. Optional, once per model: **📏 Calibrate** (section 6) sets *Overall strength* so the dials' full range stays readable.
5. Type a premise, set the dials in the left sidebar, press **✍ Write**. Drag the **⏱ time knob** back to un-write the future.

No GPU? Choose *Practice mode* to try the whole interface with canned text.

Something wrong? Open **🩺 Check this copy** at the bottom and press it once (about 2 minutes): it tries every part of the studio on the loaded model with a scratch story and gives a report to download.

## What's inside

| | |
|---|---|
| Live writing pane | sentences appear as they are written; hover a sentence to see the dials that wrote it |
| Ready dials | tone, tension, pace, surprise, mood, point of view, formality, vividness, humour, darkness, sentence length |
| Your own dials | from two opposite words, or from two passages (the same scene written two ways) |
| Proposed dials | the model reads the story and suggests pairs of opposites that fit it |
| Strength, pin, mix | per-dial strength (−2…+2) and an overall strength; 📌 keeps a dial through reset/preset/rewind; save the current combination as one dial |
| Coherence guard | capped push, size-keeping rotation, and a readability check by the plain model that eases the steering (60 %, then 35 %) and rewrites |
| Rewind | back to any sentence, optionally restoring the dials used there; undo |
| Compare & blind test | the same next sentences twice with the same seed (steered vs plain, or steering vs instruction); blind order and a running tally |
| Real vs instruction | the dials act on activations, through the prompt, both, or not at all |
| Presets, export, import | built-in and your own presets; story as Markdown; session, dials and presets as JSON |

## How the steering works

For each dial the model reads 32 short story fragments twice, once asked to write one way (e.g. *calm*) and once the other (*tense*). For every layer, the difference of the average activations at the last token is the dial's direction. While writing, forward hooks add the active directions to the residual stream of the middle layers (30–65 % of depth by default), scaled to the typical activation size there: at dial 1.0 and overall strength 1.0 the push adds up to 0.5 × the activation size, spread over those layers. With *keep activation size* on, each token's activation is rescaled to its original length after the push, so the push turns it rather than inflating it.

## Privacy

molab notebooks are public but unlisted. Anyone with the link to **your** copy can see its last outputs, so don't share your copy's link if your story is private.

## Development

`tests/` runs the notebook's cells without marimo, torch or a GPU, through a small stand-in for marimo (`tests/fakemo`) and the practice engine:

```
python -m pytest -q tests          # 60 tests: logic, steering math (numpy), full click-through
python tools/cellcheck.py steer_studio.py   # marimo rules: one definer per name, no cycles, signatures
```

## Credits

Inspired by [Spaceship IDE](https://github.com/chuanqisun/spaceship) by Chuanqi Sun (MIT) and [steer](https://github.com/harishkotra/steer) by Harish Kotra (MIT). Independent implementation; no code copied. Model: [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-27B) (Apache 2.0).

MIT licence (see `LICENSE`).
