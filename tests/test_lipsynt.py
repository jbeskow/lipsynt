import json
import math
import os

import pytest

from lipsynt import PARAMS, LipSynt, get_rig, io
from lipsynt.cli import main

HERE = os.path.dirname(__file__)
EXAMPLES = os.path.join(HERE, "..", "examples")


def synth(phones, **kw):
    ls = LipSynt(**kw)
    return ls, ls.run(phones)


def frame_at(frames, t):
    return min(frames, key=lambda fr: abs(fr["t"] - t))


def test_bilabial_closure_is_reached():
    ls, frames = synth([(0.0, 0.3, "A"), (0.3, 0.4, "P"), (0.4, 0.7, "A")])
    assert frame_at(frames, 0.35)["bilab"] == pytest.approx(1.0)
    assert frame_at(frames, 0.15)["bilab"] < 0.5


def test_labiodental_and_rounding():
    _, frames = synth([(0.0, 0.3, "I"), (0.3, 0.4, "F"), (0.4, 0.7, "U")])
    assert frame_at(frames, 0.35)["labden"] == pytest.approx(1.0)
    assert frame_at(frames, 0.15)["round"] < -0.3   # i: retracted
    assert frame_at(frames, 0.6)["round"] > 0.5     # u: rounded


def test_frames_shape_and_range():
    ls, frames = synth([(0.1, 0.4, "AA"), (0.4, 0.5, "M"), (0.5, 0.9, "OU")])
    assert len(frames) == len(ls)
    assert frames[1]["t"] == pytest.approx(1 / ls.rate)
    for fr in frames:
        assert set(fr) == {"t", *PARAMS}
        assert all(-1 <= fr[p] <= 1 for p in PARAMS)


def test_effort_scales_vowel_amplitude():
    phones = [(0.0, 0.4, "AA", 1.0), (0.4, 0.8, "AX", 1.0)]
    lo, hi = LipSynt(), LipSynt()
    lo.global_scale, hi.global_scale = 0.5, 1.5
    a = max(fr["open"] for fr in lo.run(phones))
    b = max(fr["open"] for fr in hi.run(phones))
    assert b > a


@pytest.mark.parametrize("rig", ["params", "arkit", "furhat"])
def test_rigs_finite(rig):
    _, frames = synth([(0.0, 0.2, "M"), (0.2, 0.3, "F"), (0.3, 0.6, "AA")])
    for fr in get_rig(rig).animate(frames):
        assert all(math.isfinite(v) for v in fr.values())


def test_example_files_roundtrip(tmp_path):
    for name in os.listdir(EXAMPLES):
        if name.endswith(".json"):
            phones, alpha = io.read_transcription(os.path.join(EXAMPLES, name))
            assert alpha == "IPA" and phones
    wav = os.path.join(EXAMPLES, "ship.wav")
    for fmt in ("csv", "json", "furhat", "livelink"):
        main([wav, "-f", fmt, "-o", str(tmp_path)])
    g = json.load(open(tmp_path / "ship.gesture.json"))
    assert g["class"] == "furhatos.gestures.Gesture" and "JAW_OPEN" in g["frames"][0]["params"]
    header = open(tmp_path / "ship.csv").readline().strip().split(",")
    assert header[:2] == ["Timecode", "BlendShapeCount"] and "jawOpen" in header


def test_viseme_template_rig(tmp_path):
    from lipsynt.cli import load_rig_file

    rig = load_rig_file(os.path.join(EXAMPLES, "rig_template_visemes.py"))
    _, frames = synth([(0.0, 0.3, "AA"), (0.3, 0.4, "M"), (0.4, 0.7, "U")])
    for fr in rig.animate(frames):
        assert all(0.0 <= v <= 1.0 for k, v in fr.items() if k != "t")
    assert rig({"t": 0, "open": 0.6, "round": 0.5, "bilab": 1, "labden": 0, "dental": 0})["aa"] == 0
    main([os.path.join(EXAMPLES, "ship.json"), "-R", os.path.join(EXAMPLES, "rig_template_visemes.py"),
          "-f", "json", "-o", str(tmp_path)])
    assert (tmp_path / "ship.visemes.json").exists()
