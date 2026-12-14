"""Rig mappings: articulatory parameters -> face-rig controls.

A rig is a stateless function from one frame of the five LipSynt
parameters to a dict of rig control values (blendshape weights etc.),
plus recommended amplitude scales. See RIGGING.md for the full contract
and for how to add a new rig.

Built-in rigs:

    params   identity: the five articulatory parameters themselves
    arkit    Apple ARKit 52-blendshape naming (tuned on a ReadyPlayerMe avatar)
    furhat   Furhat robot FaceCore parameters (ARKit-like + FaceGen PHONE_K)
"""

from dataclasses import dataclass, field
from typing import Callable, Dict

from .model import PARAMS


@dataclass
class Rig:
    name: str
    map: Callable[[dict], Dict[str, float]]
    # recommended LipSynt.set_scale() values for this rig
    scale: dict = field(default_factory=lambda: {"jaw": 1.0, "lips": 1.0, "consonants": 1.0})
    description: str = ""

    def __call__(self, frame):
        return self.map(frame)

    def animate(self, frames):
        """Map a list of parameter frames; each output frame keeps its 't'."""
        return [{"t": fr["t"], **self.map(fr)} for fr in frames]


def _consonants(fr):
    """Clip consonant params to [0,1] and make bilab + labden <= 1."""
    bilab = max(fr["bilab"], 0.0)
    labden = max(fr["labden"], 0.0)
    total = bilab + labden
    if total > 1:
        bilab, labden = bilab / total, labden / total
    return bilab, labden, fr["dental"]


# ----------------------------------------------------------------------
# identity

def map_params(fr):
    return {p: fr[p] for p in PARAMS}


# ----------------------------------------------------------------------
# ARKit (tuned on ReadyPlayerMe avatars; output via LiveLink CSV)

def map_arkit(fr):
    jaw = max(fr["open"], 0.0)
    rnd = max(fr["round"], 0.0)          # rounding
    spread = -min(fr["round"], 0.0)      # retraction / spreading
    bilab, labden, dental = _consonants(fr)

    stretch = 0.9 * spread
    dimple = 1.2 * spread
    lower_down = 0.5 * dental * (1 - bilab) * (1 - labden)
    return {
        "jawOpen": jaw,
        "mouthPucker": 0.8 * rnd,
        "mouthFunnel": 0.5 * rnd,
        "mouthStretchLeft": stretch,
        "mouthStretchRight": stretch,
        "mouthDimpleLeft": dimple,
        "mouthDimpleRight": dimple,
        "mouthShrugUpper": 0.5 * spread * (1 - bilab) + 1.0 * labden + 0.7 * dental,
        "mouthShrugLower": labden * (0.2 + 4.0 * jaw + 0.5 * rnd),
        # ARKit mouthClose is relative to jawOpen: to close the lips at any
        # jaw opening it has to follow jawOpen.
        "mouthClose": bilab * (jaw + 0.23 * rnd),
        "mouthRollLower": labden * (0.5 + 2.0 * jaw + 0.5 * rnd) + max(0.0, bilab - 0.8),
        "mouthRollUpper": max(0.0, bilab - 0.8),
        "mouthLowerDownLeft": lower_down,
        "mouthLowerDownRight": lower_down,
    }


# ----------------------------------------------------------------------
# Furhat FaceCore

def map_furhat(fr):
    jaw = max(fr["open"], 0.0)
    rnd = max(fr["round"], 0.0)
    spread = -min(fr["round"], 0.0)
    bilab, labden, dental = _consonants(fr)

    stretch = 0.85 * spread
    return {
        "JAW_OPEN": jaw,
        "MOUTH_PUCKER": 0.7 * rnd,
        "MOUTH_FUNNEL": 0.5 * rnd,
        "MOUTH_STRETCH_LEFT": stretch,
        "MOUTH_STRETCH_RIGHT": stretch,
        "MOUTH_SHRUG_UPPER": 0.3 * labden,
        "MOUTH_SHRUG_LOWER": labden * (0.2 + 2.0 * jaw + 0.5 * rnd),
        "MOUTH_CLOSE": bilab * (jaw + 0.2 * rnd) - 0.3 * (1 - max(bilab, labden)) * spread,
        "MOUTH_ROLL_LOWER": labden * (0.2 + 2.0 * jaw + 0.5 * rnd) + max(0.0, bilab - 0.8),
        "MOUTH_ROLL_UPPER": max(0.0, bilab - 0.8),
        # FaceGen 'K' viseme brings the teeth closer together for dentals
        "PHONE_K": 0.75 * dental,
    }


RIGS = {
    "params": Rig("params", map_params,
                  description="the five articulatory parameters (rig independent)"),
    "arkit": Rig("arkit", map_arkit, scale={"jaw": 0.3, "lips": 0.5, "consonants": 1.0},
                 description="ARKit blendshapes (tuned on ReadyPlayerMe)"),
    "furhat": Rig("furhat", map_furhat, scale={"jaw": 0.3, "lips": 0.5, "consonants": 1.0},
                  description="Furhat FaceCore parameters"),
}


def get_rig(name):
    try:
        return RIGS[name]
    except KeyError:
        raise ValueError(f"unknown rig {name!r}; available: {', '.join(RIGS)}") from None


def register_rig(rig):
    """Make a custom :class:`Rig` available by name (e.g. to the CLI)."""
    RIGS[rig.name] = rig
