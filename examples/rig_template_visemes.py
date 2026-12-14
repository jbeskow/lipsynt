"""TEMPLATE: drive a viseme-based face with LipSynt (route A in RIGGING.md).

This is a starting point, not a tuned rig: it has not been checked
visually on any face model. Shape names follow the 15 Oculus/Meta OVR
LipSync visemes (sil PP FF TH DD kk CH SS nn RR aa E ih oh ou); rename them
to match your model and tune the gains while looking at the face.

Use:  lipsynt -R examples/rig_template_visemes.py -f json examples/ship.wav
"""

from lipsynt import Rig


def clamp(x, lo=0.0, hi=1.0):
    return min(max(x, lo), hi) + 0.0  # + 0.0 turns -0.0 into 0.0


# Gains: how far along each parameter the viseme shape sits. If the 'aa'
# viseme is the widest jaw opening the model has, open=1.0 -> aa=1.0.
JAW_GAIN = 1.0
ROUND_GAIN = 1.0
SPREAD_GAIN = 1.0


def map_visemes(fr):
    o = clamp(JAW_GAIN * fr["open"])
    r = clamp(ROUND_GAIN * fr["round"])        # rounding
    s = clamp(-SPREAD_GAIN * fr["round"])      # spreading / retraction
    bilab = clamp(fr["bilab"])
    labden = clamp(fr["labden"])
    if bilab + labden > 1:
        bilab, labden = bilab / (bilab + labden), labden / (bilab + labden)
    dental = clamp(fr["dental"]) * (1 - bilab) * (1 - labden)

    # 1) vowel posture: bilinear blend over the (open, round) plane;
    #    (open=0, round=0) is the rest pose.
    vowel = {
        "aa": o * (1 - r - s),   # open, neutral lips
        "oh": o * r,             # open, rounded
        "ou": (1 - o) * r,       # close, rounded
        "E":  o * s,             # open, spread
        "ih": (1 - o) * s,       # close, spread
    }

    # 2) consonant overlay. Viseme shapes bake in their own jaw position, so
    #    a lip closure can only be guaranteed by fading the (jaw-carrying)
    #    vowel shapes out while PP / FF fade in. Dentals bring the teeth
    #    together, so they attenuate the vowel shapes partly.
    gate = (1 - bilab - labden) * (1 - 0.5 * dental)
    out = {k: v * gate for k, v in vowel.items()}
    out["PP"] = bilab
    out["FF"] = labden
    out["DD"] = dental
    return out


RIG = Rig("visemes", map_visemes,
          scale={"jaw": 1.0, "lips": 1.0, "consonants": 1.0},
          description="template mapping to 15 OVR visemes (untuned)")
