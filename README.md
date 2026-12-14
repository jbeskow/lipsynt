# LipSynt

Lip-sync animation from time-aligned phones, with adjustable articulatory
effort. It needs no training data and works with any face rig: a
pseudo-biomechanical model produces five articulatory parameter tracks, and a
small per-rig mapping turns them into blendshape or bone values.

This is the speech animation method from:

> Joakim Gustafson, Éva Székely and Jonas Beskow. 2023. **Generation of speech
> and facial animation with controllable articulatory effort for amusing
> conversational characters.** In *Proc. ACM International Conference on
> Intelligent Virtual Agents (IVA '23)*, Würzburg, Germany.
> https://doi.org/10.1145/3570945.3607289 · demos: https://www.speech.kth.se/tts-demos/iva2023/

In that paper's audiovisual matching test, this method was rated higher than
the Furhat robot's built-in lip sync, for both a commercial and a
conversational TTS voice.

## How it works

```
 audio ──► phone recognizer ──► phones + prominence ──► LipSynt ──► 5 parameter tracks ──► rig mapping ──► rig controls
 (wav)     (wav2vec2, optional)  (t0, t1, sym, prom)    (targets +   open, round, bilab,    (arkit, furhat,   (blendshapes,
                                                          relaxation) labden, dental         your own)         Furhat gesture…)
```

### The five parameters

The model draws on Öhman's (1967) account of coarticulation, where
consonant gestures sit on top of a continuous vowel movement. Two parameters
describe the vowel posture and three describe consonant articulations:

| parameter | range   | meaning |
|-----------|---------|---------|
| `open`    | 0 … 1   | jaw opening |
| `round`   | −1 … 1  | lip retraction/spreading (−1) … lip rounding/protrusion (+1) |
| `bilab`   | 0 … 1   | bilabial: lips closed (p, b, m), whatever the jaw is doing |
| `labden`  | 0 … 1   | labiodental: lower lip against upper teeth, upper lip slightly raised (f, v) |
| `dental`  | 0 … 1   | dental/lingual: lips parted, teeth close together, tongue raised (t, d, n, s, l, θ, k, ʃ …) |

### Targets and relaxation

For each phone and each parameter, the phone definition table
([`lipsynt/data/phonedef_ups.csv`](lipsynt/data/phonedef_ups.csv)) gives a
**target** value and a **strength** (weight):

* a strength of `inf` means the target must be reached, e.g. `bilab = 1` for
  /p b m/;
* a strength of `0` means the phone does not care about the parameter, so the
  value comes from the neighbouring phones. For example, /k/ leaves `round`
  free, so it takes on the rounding of the surrounding vowels;
* vowels longer than 100 ms get a raised-cosine strength window that peaks in
  the middle of the vowel.

Targets are placed on a 30 fps grid. Each track is then relaxed iteratively.
At every step, each frame is pulled towards its target, scaled by the
strength, and towards a smooth curve through its neighbours, which stands in
for minimising articulatory effort (acceleration). The paper states the
objective as E = Σ|x₍ᵢ₋₁₎ + x₍ᵢ₊₁₎ − 2xᵢ| + Σ wᵢ|xᵢ − tᵢ|. In the code it is a
gradient-style relaxation with a 5-tap smoothing kernel (`LipSynt.relax`).

### Controlling articulatory effort

Following Lindblom's hyper/hypo (H&H) theory, effort is controlled by how
large the vowel targets are and how strongly the track is pulled towards
them:

* **Prominence** (per phone, e.g. from the recognizer) scales vowel targets:
  `target' = target · scale · (1 + sens · (global_scale · prominence − 1)) + offset`.
  Here `sens` is 1 for `open`/`round` and 0 for the consonant parameters.
* **Global effort**: `global_scale` multiplies the vowel target amplitude and
  `global_weight` multiplies every strength. Values above 1 give
  hyper-articulation, values below 1 give hypo-articulation (mumbling).
  `--effort` sets both at once.
* **Per-parameter scales** (`--jaw-scale`, `--lip-scale`, `--cons-scale`)
  adjust amplitudes to a particular rig.

## Installation

```bash
pip install -e .                 # core: numpy only
pip install -e '.[plot]'         # + matplotlib, for --plot
pip install -e '.[recognize]'    # + torch/transformers etc., for audio input without a transcription
```

## Usage

### Command line

```bash
# raw articulatory parameters as CSV (columns t, open, round, bilab, labden, dental)
lipsynt examples/ship.json

# ARKit blendshapes in LiveLink Face CSV format (e.g. for ReadyPlayerMe / Unreal)
lipsynt -f livelink examples/*.json -o out/

# Furhat gesture JSON; -0.2 s offset as used with Furhat's audio latency
lipsynt -f furhat --offset -0.2 examples/*.wav -o out/

# hypo- and hyper-articulated versions, with a plot
lipsynt --effort 0.6 -p examples/ship.json
lipsynt --effort 1.5 -p examples/ship.json

# a custom rig defined in a Python file (see RIGGING.md)
lipsynt -R examples/rig_template_visemes.py -f json examples/ship.json
```

If an input is a `.wav`, a transcription with the same base name (`.json`,
`.pho` or `.lab`) is used when one exists. Otherwise the phone recognizer runs
and its output is saved as `.json`. Run `lipsynt -h` for all options.

| `-f` format | default rig | output |
|-------------|-------------|--------|
| `csv`       | `params`    | `NAME.<rig>.csv`: one column per rig control |
| `json`      | `params`    | `NAME.<rig>.json`: `{"rate", "channels", "frames": [[…], …]}` |
| `livelink`  | `arkit`     | `NAME.csv`: Unreal LiveLink Face CSV (all 61 channels; `--background` fills the channels the rig does not drive) |
| `furhat`    | `furhat`    | `NAME.gesture.json`: a `furhatos.gestures.Gesture` |

### Python

```python
from lipsynt import LipSynt, get_rig, read_transcription, to_ups

ls = LipSynt()                       # rate=30 fps
rig = get_rig("arkit")
ls.set_scale(**rig.scale)            # rig-recommended amplitudes
ls.global_scale = ls.global_weight = 1.2   # a bit hyper-articulated

phones, alphabet = read_transcription("examples/ship.json")
frames = ls.run(to_ups(phones, alphabet, ls.phonedef))   # [{'t', 'open', 'round', ...}, ...]
anim = rig.animate(frames)                               # [{'t', 'jawOpen', 'mouthClose', ...}, ...]

# or phone by phone (UPS symbols, seconds, optional prominence)
ls.start()
ls.add_phone(0.00, 0.20, "A", prominence=1.5)
ls.add_phone(0.20, 0.30, "M")
ls.add_phone(0.30, 0.60, "U")
ls.end()
frames = ls.synthesize()
```

### Input transcriptions

| format | alphabet | example |
|--------|----------|---------|
| recognizer `.json`: `{"labels": [[t0, t1, sym], …], "prominence": […]}` | IPA | `examples/*.json` |
| `{"tiers": {"phones": {"entries": […], "prominence": […]}}}` | IPA | |
| Furhat/Amazon Polly `furhatos.records.Transcription` (`.pho`) | Polly/UPS; `"prominent": true` gives prominence 1.5 | |
| `.lab`: `t0 t1 sym [prominence]` per line | IPA | |

Symbols are mapped to UPS, the alphabet of the phone definitions, through
[`lipsynt/data/unimap.tsv`](lipsynt/data/unimap.tsv), which also covers ARPAbet,
MTM and STA (`--alphabet`). Phones that cannot be mapped are skipped with a
warning, and the gap gets the `default` target. Diphthongs (`AI`, `EI`, `OU`, …)
are split into two halves.

To support new phones or languages, add rows to the phone definition CSV
(`syms` holds `/`-separated UPS symbols; the other columns are
`<param>.target` and `<param>.strength`) and, if needed, mappings to
`unimap.tsv`. To use your own copy, pass `--phonedef`.

### Phone recognizer and prominence

`lipsynt-recognize file.wav` (or `lipsynt` on a `.wav` without a
transcription) runs the multilingual phone recognizer
[`facebook/wav2vec2-xlsr-53-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft)
together with WebRTC VAD for silences. It estimates vowel prominence as
energy × duration and rescales it to roughly 0.9–2.4.

### Furhat

`scripts/furhat_play.py` plays wav files together with their generated
`.gesture.json` on a Furhat robot or the virtual Furhat, through
`furhat-remote-api`. `--builtin` uses Furhat's own lip sync instead, which
was the baseline in the paper.

## Using LipSynt with a new face rig

The articulatory tracks do not depend on any rig. To drive a new face, you
write one stateless function that maps a frame
`{open, round, bilab, labden, dental}` to the face's controls.
**[RIGGING.md](RIGGING.md)** specifies what the rig has to be able to do,
the exact meaning of each parameter, how they combine, and step-by-step
recipes for adapting ARKit, viseme-based (e.g. Oculus/Meta OVR, Azure,
Character Creator) and bone-based faces. It ends with a validation
checklist.

## Repository layout

```
lipsynt/
  model.py        LipSynt: phone targets + relaxation -> parameter tracks
  rigs.py         Rig mappings: params, arkit, furhat (+ register_rig)
  io.py           transcription readers; CSV / JSON / LiveLink / Furhat writers
  phonemap.py     phonetic alphabet mapping
  recognize.py    wav2vec2 phone recognizer + prominence (optional)
  plot.py         plot tracks, targets and labels (optional)
  cli.py          `lipsynt` command
  data/           phonedef_ups.csv (phone targets), unimap.tsv (alphabets)
examples/         example utterances (wav + recognizer json), viseme rig template
scripts/          furhat_play.py
tests/
RIGGING.md        rig requirements and adaptation guide
```

## Citation

```bibtex
@inproceedings{gustafson2023generation,
  title     = {Generation of speech and facial animation with controllable articulatory effort for amusing conversational characters},
  author    = {Gustafson, Joakim and Sz{\'e}kely, {\'E}va and Beskow, Jonas},
  booktitle = {Proceedings of the 23rd ACM International Conference on Intelligent Virtual Agents (IVA '23)},
  year      = {2023},
  publisher = {ACM},
  doi       = {10.1145/3570945.3607289}
}
```

## License

MIT, see [LICENSE](LICENSE).
