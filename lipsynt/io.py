"""Reading phone transcriptions and writing animation files."""

import csv
import json
import logging
import os

from .phonemap import PhoneMap

log = logging.getLogger(__name__)

# Amazon Polly / Furhat symbols that are not in the UPS phone definitions
POLLY_MAP = {"AU": "AH", "EU": "O", "RA": "R", "EI": "EH", "J": "IH"}


# ----------------------------------------------------------------------
# input

def read_transcription(path):
    """Read a time-aligned phone transcription.

    Returns ``(phones, alphabet)`` where phones is a list of
    ``(t0, t1, symbol, prominence)`` and alphabet names the symbol set.

    Supported formats:

    * ``.json`` from :mod:`lipsynt.recognize`:
      ``{"labels": [[t0, t1, ipa], ...], "prominence": [p, ...]}``  (IPA)
    * ``.json`` with ``{"tiers": {"phones": {"entries": [...], "prominence": [...]}}}`` (IPA)
    * Furhat ``furhatos.records.Transcription`` JSON (``.pho``), e.g. from
      Amazon Polly: ``{"phones": [{"name", "start", "end", "prominent"}, ...]}``
      (alphabet ``polly``; prominent phones get prominence 1.5)
    * ``.lab``: whitespace separated ``t0 t1 symbol [prominence]`` per line (IPA)
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".lab":
        phones = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                prom = float(parts[3]) if len(parts) > 3 else 1.0
                phones.append((float(parts[0]), float(parts[1]), parts[2], prom))
        return phones, "IPA"

    with open(path, encoding="utf-8") as f:
        meta = json.load(f)

    if meta.get("class") == "furhatos.records.Transcription":
        phones = [(p["start"], p["end"], p["name"], 1.5 if p.get("prominent") else 1.0)
                  for p in meta["phones"] if p.get("name")]
        return phones, "polly"

    if "tiers" in meta:
        tier = meta["tiers"]["phones"]
        labels, prom = tier["entries"], tier.get("prominence")
    elif "labels" in meta:
        labels, prom = meta["labels"], meta.get("prominence")
    else:
        raise ValueError(f"{path}: unrecognised transcription format")
    prom = prom or [1.0] * len(labels)
    return [(t0, t1, sym, p) for (t0, t1, sym), p in zip(labels, prom)], "IPA"


def to_ups(phones, alphabet="IPA", phonedef=None):
    """Map phone symbols to UPS (the alphabet of the phone definitions).

    alphabet: IPA, ARPA, MTM, STA, UPS or polly. Unmappable symbols are
    dropped with a warning (the gap is filled with the 'default' target).
    """
    if alphabet in ("UPS", "polly"):
        extra = POLLY_MAP if alphabet == "polly" else {}
        mapper = lambda s: extra.get(s, s)
    else:
        pm = PhoneMap(alphabet, "UPS", stripchars="012:")
        pm.m.update({"/": "_s", ".": "_s"})
        mapper = pm.map

    out = []
    for t0, t1, sym, prom in phones:
        ups = mapper(sym)
        if not ups or (phonedef is not None and ups not in phonedef
                       and ups not in _diphthongs()):
            log.warning("unmapped phone %r (%s)", sym, alphabet)
            continue
        out.append((t0, t1, ups, prom))
    return out


def _diphthongs():
    from .model import DIPHTHONGS
    return DIPHTHONGS


# ----------------------------------------------------------------------
# output

def write_table(path, anim, delimiter=","):
    """Write frames (list of dicts with 't' first) as CSV with a header."""
    keys = list(anim[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(keys)
        for fr in anim:
            w.writerow([f"{fr[k]:.5f}" for k in keys])


def write_json(path, anim, rate):
    keys = [k for k in anim[0] if k != "t"]
    data = {"rate": rate, "channels": keys,
            "frames": [[round(fr[k], 5) for k in keys] for fr in anim]}
    with open(path, "w") as f:
        json.dump(data, f)


def furhat_gesture(anim, threshold=0.001):
    """Build a furhatos Gesture dict from ``furhat`` rig frames.

    Only parameters that changed by more than ``threshold`` since the last
    frame are written.
    """
    frames, prev = [], {}
    for fr in anim:
        params = {}
        for par, val in fr.items():
            if par == "t":
                continue
            val = round(val, 4)
            if par not in prev or abs(val - prev[par]) > threshold:
                params[par] = val
                prev[par] = val
        frames.append({"time": [fr["t"]], "params": params})
    return {"class": "furhatos.gestures.Gesture", "frames": frames}


def write_furhat_gesture(path, anim):
    with open(path, "w") as f:
        json.dump(furhat_gesture(anim), f, indent=4)


LIVELINK_HEADER = [
    "Timecode", "BlendShapeCount",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    "eyeSquintRight", "eyeWideRight", "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft",
    "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft", "jawForward", "jawRight",
    "jawLeft", "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthRight", "mouthLeft",
    "mouthSmileRight", "mouthSmileLeft", "mouthFrownRight", "mouthFrownLeft", "mouthDimpleRight",
    "mouthDimpleLeft", "mouthStretchRight", "mouthStretchLeft", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthPressRight", "mouthPressLeft",
    "mouthLowerDownRight", "mouthLowerDownLeft", "mouthUpperUpRight", "mouthUpperUpLeft",
    "browDownRight", "browDownLeft", "browInnerUp", "browOuterUpRight", "browOuterUpLeft",
    "cheekPuff", "cheekSquintRight", "cheekSquintLeft", "noseSneerRight", "noseSneerLeft",
    "tongueOut", "HeadYaw", "HeadPitch", "HeadRoll", "LeftEyeYaw", "LeftEyePitch", "LeftEyeRoll",
    "RightEyeYaw", "RightEyePitch", "RightEyeRoll",
]


def read_livelink_csv(path):
    """Read a LiveLink Face CSV; returns a list of value rows (Timecode etc. stripped)."""
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    return [[float(v) for v in r[2:]] for r in rows]


def write_livelink_csv(path, anim, background=None):
    """Write ``arkit`` rig frames as a LiveLink Face style CSV.

    background: optional rows (as from :func:`read_livelink_csv`) supplying
    values for channels the rig does not drive (e.g. eyes, brows, head from
    an idle recording); must have at least as many rows as ``anim``.
    """
    channels = LIVELINK_HEADER[2:]
    lower = {k.lower(): k for k in anim[0] if k != "t"}
    with open(path, "w") as f:
        f.write(",".join(LIVELINK_HEADER) + "\n")
        for i, fr in enumerate(anim):
            t = fr["t"]
            tc = "00:00:00:{}{}".format(str(int(t)).zfill(2), str(t % 1.0)[1:4])
            row = [tc, str(len(channels))]
            for j, ch in enumerate(channels):
                if ch.lower() in lower:
                    val = fr[lower[ch.lower()]]
                elif background:
                    val = float(background[i][j])
                else:
                    val = 0.0
                row.append(f"{val:.5f}")
            f.write(",".join(row) + "\n")
