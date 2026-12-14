# Rig requirements and adaptation guide

This document tells you, a person or an agent, how to make a face model
work with LipSynt. That means either writing a **rig mapping**, a Python
function from LipSynt's five articulatory parameters to the face's controls,
or adding a few shapes to the face so that such a mapping can work well.

Contents: [1. The interface](#1-the-interface) ·
[2. Parameter semantics](#2-parameter-semantics-the-seven-key-poses) ·
[3. How parameters combine](#3-how-the-parameters-combine-over-time) ·
[4. Requirements on the rig](#4-requirements-on-the-rig) ·
[5. Adapting common rig types](#5-adapting-common-rig-types) ·
[6. Viseme-based models](#6-converting-a-viseme-based-face-model) ·
[7. Validation checklist](#7-validation-checklist)

---

## 1. The interface

LipSynt outputs one **frame** per 1/30 s:

```python
{"t": 1.2333, "open": 0.21, "round": -0.43, "bilab": 0.0, "labden": 0.0, "dental": 0.86}
```

A rig is a `lipsynt.Rig`:

```python
from lipsynt import Rig

def map_myface(fr: dict) -> dict[str, float]:
    ...                      # use fr["open"], fr["round"], fr["bilab"], fr["labden"], fr["dental"]
    return {"jaw_open": ..., "lips_closed": ...}   # rig control name -> value

RIG = Rig("myface", map_myface,
          scale={"jaw": 1.0, "lips": 1.0, "consonants": 1.0})
```

* Put it in a file and run `lipsynt -R myface_rig.py -f csv|json …`, or call
  `lipsynt.register_rig(RIG)` from Python.
* `scale` holds the recommended amplitude settings for this rig. They are
  applied to the **targets before smoothing** (`LipSynt.set_scale`):
  `jaw` scales `open` and `lips` scales `round` (both are also modulated by
  prominence and effort), while `consonants` scales `bilab`, `labden` and
  `dental`. The built-in ARKit and Furhat rigs use `jaw=0.3, lips=0.5`.
  Choose one convention and keep to it: either write the mapping so that
  parameter value 1.0 is the full extreme pose and set `scale` to taste,
  **or** leave `scale` at 1.0 and put the gains inside the mapping.
* The mapping **must be stateless and continuous**. It is called on each
  frame independently, and the input tracks are already smooth, so any
  smooth function keeps them smooth. Do not use thresholds, argmax or
  "pick the dominant viseme" logic: they cause popping.
* Return values in whatever range the rig expects (usually 0…1).
  **Clamp** them yourself.

Reference implementations are in [`lipsynt/rigs.py`](lipsynt/rigs.py):
`map_arkit` (ARKit 52 blendshapes, tuned on a ReadyPlayerMe avatar) and
`map_furhat` (Furhat FaceCore). A template for viseme rigs is in
[`examples/rig_template_visemes.py`](examples/rig_template_visemes.py).

### Value ranges you will actually receive

| param | nominal | in practice (scale 1.0, effort 1.0) | notes |
|-------|---------|-------------------------------------|-------|
| `open`   | 0…1  | ≈ 0 … 0.9 | clipped to [−1, 1]; can be < 0 only if you use a negative jaw offset; treat < 0 as 0. Prominence/effort can push it to 1 |
| `round`  | −1…1 | ≈ −1 … 0.8 | negative = spread (/i/), positive = rounded (/u/) |
| `bilab`  | 0…1  | 0 … 1 | exactly 1.0 during /p b m/ |
| `labden` | 0…1  | 0 … 1 | exactly 1.0 during /f v/ |
| `dental` | 0…1  | 0 … ≈0.6 | strength is finite, so it seldom reaches 1 |

`bilab + labden` can briefly exceed 1 in a transition such as /mf/. Normalize
them so that `bilab + labden ≤ 1` (as `lipsynt.rigs._consonants` does).

---

## 2. Parameter semantics: the seven key poses

These are the poles of the parameter space (Fig. 2 of the IVA 2023 paper).
A rig is compatible when it can produce each pose **and** the combinations
described in section 3. For each pose: the frame that requests it, and what
the face should look like.

| # | pose | frame | appearance |
|---|------|-------|------------|
| 0 | **rest** | all 0 | Relaxed neutral mouth: teeth together or nearly so, lips together or barely parted, no spreading or rounding. This is also the silence pose. |
| 1 | **open** | `open=1` | Maximum speech jaw opening, as for /ɑ/ in *father*. The jaw rotates down and the lower lip and teeth follow passively. Lips are neither rounded nor spread. |
| 2 | **rounded** | `round=+1` | Lips protruded and rounded into a small opening, as for /u/ in *boot* or /w/. Jaw not opened (that is `open`'s job). |
| 3 | **retracted** | `round=−1` | Lips spread and corners pulled back, lips thinned against the teeth, as for /i/ in *beet*. Jaw not opened. |
| 4 | **bilabial** | `bilab=1` | Upper and lower lip pressed together across the whole width (/p b m/). **Must hold at any jaw opening and any rounding** (see 3.2). |
| 5 | **labiodental** | `labden=1` | Lower lip raised and slightly tucked in so that it touches the upper front teeth, with the upper lip slightly raised to show the teeth (/f v/). Must hold at moderate jaw opening and with rounding. |
| 6 | **dental** | `dental=1` | Lips slightly parted, teeth brought close together (jaw nearly closed, upper and lower teeth visible), tongue tip raised to the teeth or alveolar ridge if the model has a tongue. Used for all lingual consonants (t d n s z l θ ð ʃ tʃ r k g ŋ h). |

The vowel parameters span a 2-D plane. Its corners give the cardinal vowel
shapes:

```
              round = −1 (spread)      round = 0          round = +1 (rounded)
open = 0      /i/  "beet"              rest               /u/  "boot"
open ≈ 0.5    /ɛ/  "bet"               /ə/ "comma"        /o/  "boat"
open = 1      /æ/  "bat"               /ɑ/ "father"       /ɔ/  "bought"
```

The targets for every phone are in
[`lipsynt/data/phonedef_ups.csv`](lipsynt/data/phonedef_ups.csv). For example,
`AA`: open 0.8, round 0.5; `I`: open 0.2, round −0.8; `U`: open 0, round 1;
`B/P/M`: open 0.2, bilab 1 (strength `inf`), round free (strength 0).

---

## 3. How the parameters combine over time

The rig only ever sees single frames, but those frames come from
coarticulated tracks. The following combinations **do** occur and must look
right.

### 3.1 Vowel posture is continuous and additive

`open` and `round` vary smoothly and independently: a jaw opening can come
with any amount of rounding or spreading. Model the two as **separate,
additive controls**, a jaw control plus one lip-shape axis. Do not treat
them as a set of discrete vowel shapes.

### 3.2 Consonants are superimposed on the vowel posture

`bilab`, `labden` and `dental` rise and fall over about 100–200 ms while
`open` and `round` keep following the vowels. Consequences:

* **Bilabial closure at non-zero jaw.** During /p b m/, `open` is pulled
  towards 0.2 · jaw-scale and is often higher in fast or prominent speech,
  because the jaw is still moving from or towards a vowel. The lips must
  close anyway, so the bilabial control has to close the lips **relative to
  the current jaw position**. In ARKit this is `mouthClose`, which is
  defined as "lips together while `jawOpen` is applied". That is why the
  ARKit mapping uses `mouthClose = bilab · (jawOpen + 0.23 · round)`. A rig
  whose only closure shape assumes a closed jaw will show visibly open lips
  on /m/ in *"I am a…"*. This is the most common incompatibility; see
  section 6 for fixes.
* **Bilabial and labiodental closure with rounding.** In *"upu"* or
  *"ovo"*, `round` stays high through the consonant (it has strength 0 for
  /p/), so closure has to work with protruded lips. Rounding while
  `bilab = 1` should give closed, protruded lips. Rounding should not pull
  the lips apart.
* **Spreading during dentals.** In *"see"* or *"tea"*, `round ≈ −0.8` and
  `dental ≈ 0.5` occur together.
* `bilab` and `labden` exclude each other (after normalization), but either
  one can overlap with `dental` in clusters such as /mt/ and /ft/. The
  reference mappings fade `dental` effects out as `(1 − bilab)(1 − labden)`.

### 3.3 Amplitude depends on effort and prominence

Hyper-articulation (`--effort > 1`, prominent syllables) gives larger
`open`/`round` excursions and tighter target tracking. Hypo-articulation
gives small excursions. The mapping should respond **roughly linearly** over
the whole range, so that "a bit more open" looks like a bit more open rather
than saturating or switching shape.

---

## 4. Requirements on the rig

**Required**, without which lip sync will look wrong:

1. **Jaw opening** that is independent of lip shape: a jaw bone rotation or
   a pure jaw-open blendshape (pose 1).
2. **Lip rounding/protrusion** (pose 2), usable with the jaw open or closed.
3. **Lip spreading/retraction** (pose 3), usable with the jaw open or closed.
4. **Lip closure that works at any jaw opening** (pose 4): a "lips together"
   corrective relative to jaw open, like ARKit `mouthClose`, or a way to
   fake it (section 6.2).
5. **Lower lip to upper teeth** (pose 5).
6. A way to bring the **teeth together with lips parted** (pose 6). In many
   rigs this is just a reduced jaw opening plus a slight lip part or
   upper-lip raise.

**Recommended:**

* Separate upper and lower lip controls (roll, shrug, raise/lower) for
  better /f v/ and bilabial pressing (ARKit `mouthRoll*`, `mouthShrug*`,
  `mouthLowerDown*`).
* A tongue-tip raise for dentals and alveolars.
* Left/right symmetric pairs. LipSynt drives both sides with the same value.

**Not used by LipSynt.** These are left free for other animation layers:
eyes, brows, cheeks, head, smiles and frowns, the tongue beyond dentals.
With `-f livelink`, `--background` fills these channels from an idle
recording.

---

## 5. Adapting common rig types

### ARKit 52 blendshapes (ReadyPlayerMe, MetaHuman via LiveLink, VRM with perfect-sync, …)

Use the built-in `arkit` rig (`-f livelink` or `-r arkit`). It uses `jawOpen,
mouthClose, mouthPucker, mouthFunnel, mouthStretch{L,R}, mouthDimple{L,R},
mouthRoll{Upper,Lower}, mouthShrug{Upper,Lower}, mouthLowerDown{L,R}`. If
another ARKit avatar's shapes differ in strength, copy `map_arkit` and
adjust the gains.

### Furhat

Use the built-in `furhat` rig (`-f furhat`). It outputs a `furhatos` gesture
with ARKit-like parameters plus FaceGen `PHONE_K`, which brings the teeth
together for dentals.

### Bone/joint rigs

* `open` → jaw bone rotation, linear in the parameter. Pick the maximum
  angle so that `open = 1` matches a wide /ɑ/ (typically 12–20° for a
  human-scale head).
* `round` > 0 → lip-corner joints inward and lip joints forward. `round` < 0
  → lip-corner joints outward and back.
* `bilab` → upper and lower lip joints moved towards each other by an amount
  that **compensates for the current jaw rotation**, e.g. lower-lip offset
  = `bilab × (lip gap caused by jaw at open=fr["open"])`.
* `labden` → lower-lip joint up and back towards the upper teeth, also
  compensated for jaw rotation. Upper lip slightly up.
* `dental` → reduce the effective jaw rotation, e.g. `jaw_angle = max_angle
  · open · (1 − 0.5 · dental)`, and part the lips slightly.

### Generic articulatory blendshapes

If you can author shapes, make these seven (or reuse equivalents), and the
mapping becomes nearly one-to-one:

| shape | built as | driven by |
|-------|----------|-----------|
| `JawOpen` | pose 1 | `open` |
| `LipsRound` | pose 2 with jaw closed | `max(round, 0)` |
| `LipsSpread` | pose 3 with jaw closed | `max(−round, 0)` |
| `LipsClose` | **corrective**: with `JawOpen = 1` applied, sculpt the lips back together; store the delta | `bilab · open` (the delta scales with the gap it closes) |
| `LipsCloseRest` | small extra press from the rest pose (optional) | `bilab` |
| `LowerLipTuck` | pose 5 relative to rest, plus a corrective relative to `JawOpen` | `labden`, `labden · open` |
| `TeethClose` | negative jaw delta, or simply reduce `JawOpen` | `dental` |

---

## 6. Converting a viseme-based face model

Viseme rigs have one shape per phoneme class, for example the 15 Oculus/Meta
OVR LipSync visemes `sil PP FF TH DD kk CH SS nn RR aa E ih oh ou`, the
22 Azure/Microsoft visemes, or Character Creator/iClone `AE Ah B_M_P Ch_J EE
Er F_V Ih K_G_H_NG Oh R S_Z T_L_D_N Th W_OO`. Each shape bakes in **both** a
jaw position and a lip shape, and was sculpted to be used on its own. That
conflicts with sections 3.1–3.2. There are two ways to adapt such a model.

### 6.1 Route A: mapping layer only (no new geometry)

Express each frame as a blend of the existing viseme shapes. A working
template is in [`examples/rig_template_visemes.py`](examples/rig_template_visemes.py).
The recipe:

1. **Classify the visemes** by where they sit in parameter space. Ideally,
   render each one and estimate (open, round) by eye or by measuring the
   mouth geometry:

   | role | OVR | Azure (id) | CC/iClone | approx. (open, round) |
   |------|-----|-----------|-----------|----------------------|
   | open, neutral lips | `aa` | 2 (ɑ) | `Ah` | (1, 0) |
   | open, rounded | `oh` | 3 (ɔ), 8 (o) | `Oh` | (0.7, 0.7) |
   | closed, rounded | `ou` | 7 (w, u) | `W_OO` | (0, 1) |
   | open, spread | `E` | 4 (ɛ, ʊ) | `AE` | (0.6, −0.5) |
   | closed, spread | `ih` | 6 (j, i, ɪ) | `EE` / `Ih` | (0.2, −0.9) |
   | bilabial | `PP` | 21 (p b m) | `B_M_P` | `bilab` |
   | labiodental | `FF` | 18 (f v) | `F_V` | `labden` |
   | dental/lingual | `DD`, `SS`, `nn`, `TH`, `kk` | 19 (t d n …), 15 (s z), 17 (ð) | `T_L_D_N`, `S_Z`, `Th` | `dental` |
   | rest | `sil` | 0 | (none) | all 0 |

2. **Vowel posture as a bilinear blend** over the (open, round) plane, with
   rest at (0, 0). With `o = clamp(open)`, `r = clamp(round)`,
   `s = clamp(−round)`:

   ```
   w_open_neutral  = o · (1 − r − s)      e.g. aa
   w_open_rounded  = o · r                e.g. oh
   w_close_rounded = (1 − o) · r          e.g. ou
   w_open_spread   = o · s                e.g. E
   w_close_spread  = (1 − o) · s          e.g. ih
   ```

   Weights sum to at most 1, so the result stays inside the sculpted range.
   If a viseme sits at, say, open = 0.6 rather than 1, divide `o` by 0.6
   for that column, or set `JAW_GAIN` in the template accordingly.

3. **Consonants as a gated overlay.** The vowel visemes carry jaw opening,
   so the lips can only be guaranteed to close by fading the vowel posture
   out as the closure fades in:

   ```
   gate   = (1 − bilab − labden) · (1 − k · dental)      # k ≈ 0.3–0.6
   vowel weights *= gate
   PP = bilab;  FF = labden;  DD = dental · (1 − bilab) · (1 − labden)
   ```

   The trade-off is that the jaw visibly closes during /p b m f v/ instead
   of the lips closing over an open jaw. With the smooth `bilab` tracks this
   usually reads well, but the mouth looks more "chewy" in fast,
   hyper-articulated speech. A rounded vowel next to /p/ also loses its
   rounding during the closure. If the model has a protruded-closed shape
   (`B_M_P` is sometimes sculpted that way), blend in some of it in
   proportion to `bilab · r`.

4. **Do not** pick one viseme per phone or use argmax. The whole point is
   that the continuous tracks carry the coarticulation.

5. Set `scale={"jaw": 1.0, "lips": 1.0, "consonants": 1.0}` to start. Tune
   `JAW_GAIN` / `ROUND_GAIN` / `SPREAD_GAIN`, or `scale`, until a normal
   utterance looks neither exaggerated nor mumbled. The Furhat and ARKit
   rigs needed `jaw=0.3, lips=0.5`, which shows that typical viseme
   intensities are much larger than conversational speech needs.

### 6.2 Route B: derive articulatory shapes from the visemes (geometry edit)

If you can edit the mesh (for example in Blender with shape keys), you can
remove the jaw/lip entanglement and then use the near one-to-one mapping
from section 5:

1. **`JawOpen`**: if the model has a jaw bone, use it. Otherwise take `aa`,
   or better, `aa` with its lip shape removed: on the lip region, blend
   towards `rest + (aa − rest) · jaw-only mask` so that the lips just follow
   the jaw.
2. **`LipsRound`** = `ou`. If `ou` opens the jaw, subtract the jaw part, or
   mask the delta to the lip region.
3. **`LipsSpread`** = `ih`/`EE`, with the jaw part removed the same way.
4. **`LipsClose` corrective**: apply `JawOpen = 1`, then sculpt the lips
   together (starting from `PP`'s lip shape moved down with the jaw), and
   save the result **minus** `JawOpen` as a delta. Drive it with
   `bilab · open`, plus `PP` itself with `bilab · (1 − open)` for the press
   at rest. Blender: a shape key with "relative to" `JawOpen`, or a
   combination/corrective key driven by the product.
5. **`LowerLipTuck`** = `FF` lip region, with a corrective relative to
   `JawOpen` as in step 4.
6. **`Dental`** = `DD`/`T_L_D_N`, which usually already has teeth close
   together and lips slightly parted.

Then write the mapping as in "Generic articulatory blendshapes" (section 5).
This route gives the same quality as the ARKit rig.

### 6.3 What to deliver

For a converted rig, deliver:

* `<name>_rig.py` defining `RIG = lipsynt.Rig(...)`, runnable with
  `lipsynt -R <name>_rig.py -f json …`;
* if you used route B, the modified model with the new shape keys and their
  names;
* rendered results for the validation set below.

---

## 7. Validation checklist

Render single frames for the key poses and check them against section 2:

```python
from lipsynt.cli import load_rig_file
rig = load_rig_file("myface_rig.py")               # your file
z = dict(t=0, open=0, round=0, bilab=0, labden=0, dental=0)
poses = {
    "rest": z, "open": {**z, "open": 1}, "rounded": {**z, "round": 1},
    "retracted": {**z, "round": -1}, "bilabial": {**z, "bilab": 1, "open": 0.3},
    "labiodental": {**z, "labden": 1, "open": 0.3}, "dental": {**z, "dental": 1, "open": 0.2},
    # combinations from section 3
    "bilab+round": {**z, "bilab": 1, "round": 0.8, "open": 0.1},
    "bilab+open":  {**z, "bilab": 1, "open": 0.6},
    "spread+dental": {**z, "round": -0.8, "dental": 0.6, "open": 0.1},
}
for name, fr in poses.items():
    print(name, rig(fr))      # apply to the model and render
```

Then render whole utterances. Use `examples/*.json`, or write `.lab` files
with phones for test words, and check the following:

| test | look for |
|------|----------|
| "papa", "mama", "I am a…" | lips **fully** closed on every /p b m/, including the one after an open vowel |
| "upu", "oboe", "rumba" | closure with rounded lips; rounding kept through the consonant (if route A is used, acceptable loss) |
| "fifty", "ovo", "five" | lower lip meets the upper teeth on every /f v/ |
| "see", "tea", "keep" | spread lips, teeth close, no lip closure |
| "we woo", "you" | strong rounding, small jaw |
| "father", "bat" | large jaw opening, neutral vs. spread lips |
| `--effort 0.6` vs `--effort 1.5` on the same file | clearly smaller vs. larger movements, both natural; no saturation or popping |
| any file | no frame-to-frame jumps; all outputs within the rig's valid range |

Finally, play an utterance against its audio. If the mouth seems late, use
`--offset` to shift the animation; negative values make it lead.
