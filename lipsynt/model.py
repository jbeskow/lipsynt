"""Core LipSynt model: phone sequence -> five articulatory parameter tracks.

The five parameters (see Gustafson, Székely & Beskow, IVA 2023, Fig. 2):

    open    jaw opening                         [0 .. 1]
    round   retraction (-1) .. rounding (+1)    [-1 .. 1]
    bilab   bilabial closure (lips closed)      [0 .. 1]
    labden  labiodental (lower lip to teeth)    [0 .. 1]
    dental  dental/alveolar (lips parted,
            teeth close, tongue raised)         [0 .. 1]

Every phone defines, for each parameter, a *target* and a *strength*
(weight). Targets are placed on a frame grid at ``rate`` fps and a smooth
trajectory is found that balances adherence to the targets (weighted by
strength) against curvature / articulatory effort. A strength of ``inf``
pins the trajectory to the target (e.g. lip closure for p/b/m); a strength
of 0 leaves the parameter free to be shaped by its neighbours
(co-articulation).
"""

import copy
import csv
import logging
import math
from importlib import resources

import numpy as np

log = logging.getLogger(__name__)

PARAMS = ("open", "round", "bilab", "labden", "dental")
PROPS = ("target", "strength")

# Per-parameter modifiers applied to the phone definitions:
#   target'   = target * scale * (1 + sens * (global_scale * prominence - 1)) + offset
#   strength' = strength * global_weight * weight * phone_weight
# 'sens' controls how much a parameter responds to prominence (vowel
# parameters do, consonant parameters don't).
DEFAULT_PARAM_CONFIG = {
    "open": {"weight": 1.0, "scale": 1.0, "offset": 0.0, "sens": 1.0},
    "round": {"weight": 1.0, "scale": 1.0, "offset": 0.0, "sens": 1.0},
    "bilab": {"weight": 1.0, "scale": 1.0, "offset": 0.0, "sens": 0.0},
    "labden": {"weight": 1.0, "scale": 1.0, "offset": 0.0, "sens": 0.0},
    "dental": {"weight": 1.0, "scale": 1.0, "offset": 0.0, "sens": 0.0},
}

# Diphthongs are split into two halves with separate targets.
DIPHTHONGS = {
    "EI": ("E", "I"), "AU": ("A", "UH"), "OI": ("AO", "I"),
    "AI": ("A", "I"), "IYX": ("I", "AX"), "UYX": ("Y", "AX"),
    "EHX": ("EH", "AX"), "UWX": ("U", "AX"),
    "OWX": ("O", "AX"), "AOX": ("AO", "AX"), "OU": ("AO", "UH"),
}


def _default_phonedef():
    return resources.files("lipsynt").joinpath("data/phonedef_ups.csv")


def load_phonedef(path=None):
    """Load phone definitions from CSV.

    Each row holds a '/'-separated group of UPS symbols (column ``syms``)
    and ``<param>.target`` / ``<param>.strength`` columns. Missing columns
    default to 0. ``inf`` is a valid strength. The row ``default`` is used
    for gaps and padding; ``_s`` is silence.
    """
    phonedef = {}
    with open(path or _default_phonedef(), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            values = {}
            for par in PARAMS:
                for prop in PROPS:
                    key = f"{par}.{prop}"
                    values[key] = float(row[key]) if row.get(key) not in (None, "") else 0.0
            for sym in row["syms"].split("/"):
                phonedef[sym.strip()] = dict(values)
    return phonedef


class LipSynt:
    """Articulatory lip-sync synthesizer.

    Typical use::

        ls = LipSynt()
        ls.start()
        for t0, t1, sym, prom in phones:   # UPS symbols, seconds
            ls.add_phone(t0, t1, sym, prom)
        ls.end()
        frames = ls.synthesize()  # [{'t':..., 'open':..., 'round':..., ...}, ...]

    or simply ``frames = ls.run(phones)``.
    """

    def __init__(self, phonedef=None, rate=30, stepsize=0.01, maxiter=5000,
                 eps=1e-3, clipgrad=0.02):
        self.phonedef = load_phonedef(phonedef)
        self.rate = rate            # frames per second (also sets smoothing strength)
        self.stepsize = stepsize    # relaxation step size
        self.maxiter = maxiter      # max relaxation iterations
        self.eps = eps              # convergence threshold on max update
        self.clipgrad = clipgrad    # max update per frame per iteration
        self.params = copy.deepcopy(DEFAULT_PARAM_CONFIG)
        self.global_scale = 1.0     # hyper (>1) / hypo (<1) articulation: target amplitude
        self.global_weight = 1.0    # hyper (>1) / hypo (<1) articulation: target strength
        self.start()

    # ------------------------------------------------------------------
    # configuration helpers

    def set_scale(self, jaw=None, lips=None, consonants=None):
        """Scale target amplitudes for jaw (open), lips (round) and consonant params."""
        if jaw is not None:
            self.params["open"]["scale"] = jaw
        if lips is not None:
            self.params["round"]["scale"] = lips
        if consonants is not None:
            for p in ("bilab", "labden", "dental"):
                self.params[p]["scale"] = consonants

    # ------------------------------------------------------------------
    # building the target track

    def start(self):
        """Reset and begin a new utterance (pads with two 'default' frames)."""
        self.labels = []
        self.frames = []
        self.trk = {f"{p}.{q}": [] for p in PARAMS for q in PROPS}
        self._append("default")
        self._append("default")

    def end(self):
        """Close the utterance (pads with two 'default' frames)."""
        self._append("default")
        self._append("default")

    def _append(self, sym, prominence=1.0, weight=1.0):
        for key, val in self.phonedef[sym].items():
            par, prop = key.split(".")
            c = self.params[par]
            if prop == "target":
                val = val * c["scale"] * (1 + c["sens"] * (self.global_scale * prominence - 1)) + c["offset"]
            else:
                val = val * self.global_weight * c["weight"] * weight
            self.trk[key].append(val)

    def __len__(self):
        return len(self.trk["open.target"])

    def _next_t(self):
        return len(self) / self.rate

    def add_phone(self, t0, t1, sym, prominence=1.0, weight=1.0):
        """Add a phone (UPS symbol) spanning t0..t1 seconds.

        prominence: >1 for prominent/stressed syllables; scales vowel targets.
        weight:     multiplies target strengths for this phone.

        Phones must be added in time order. Gaps are filled with 'default'.
        """
        t0, t1 = float(t0), float(t1)
        if sym in DIPHTHONGS:
            tmid = (t0 + t1) / 2
            s1, s2 = DIPHTHONGS[sym]
            self.add_phone(t0, tmid, s1, prominence)
            self.add_phone(tmid, t1, s2, prominence)
            return
        if sym not in self.phonedef:
            raise KeyError(f"no phone definition for {sym!r}")

        while self._next_t() < t0:
            self._append("default")

        dur = t1 - t0
        # NB: as in the original implementation, prominence only affects
        # phones of 100 ms or longer (in practice: vowels).
        if dur <= 1 / self.rate or self._next_t() >= t1:
            # shorter than a frame: still gets one target frame
            self._append(sym, weight=weight)
        elif dur < 0.1:
            while self._next_t() < t1:
                self._append(sym, weight=weight)
        else:
            # long phones: raised-cosine strength window, strongest mid-phone
            while self._next_t() < t1:
                phi = (self._next_t() - t0) / dur
                w = (1 - math.cos(phi * 2 * math.pi)) / 2
                self._append(sym, prominence=prominence, weight=weight * w)

        self.labels.append((t0, t1, sym, prominence))

    # ------------------------------------------------------------------
    # optimisation

    def relax(self, target, strength):
        """Find a smooth trajectory close to ``target`` (weighted by ``strength``).

        Iterative relaxation: each frame is pulled towards its target with
        force ``strength * (target - x)`` and towards a smooth curve through
        its neighbours with force ``rate * (smooth(x) - x)``. Frames with
        strength > 1e3 (e.g. ``inf``) are fixed at their target. The first
        and last two frames are fixed (padding).
        """
        target = np.asarray(target, dtype=float)
        strength = np.asarray(strength, dtype=float)
        n = len(target)
        x = target.copy()
        free = np.zeros(n, dtype=bool)
        free[2:n - 2] = np.abs(strength[2:n - 2]) <= 1e3
        s = np.where(free, strength, 0.0)
        t = np.where(free, target, 0.0)

        for _ in range(self.maxiter):
            dx = np.zeros(n)
            smooth = (x[:-4] + 4 * x[1:-3] + 4 * x[3:-1] + x[4:]) / 10
            dx[2:n - 2] = (t[2:n - 2] - x[2:n - 2]) * s[2:n - 2] + self.rate * (smooth - x[2:n - 2])
            dx[~free] = 0.0
            dx *= self.stepsize
            maxdx = np.max(np.abs(dx))
            if math.isnan(maxdx):
                raise FloatingPointError("relaxation diverged (NaN)")
            if maxdx < self.eps:
                break
            if self.clipgrad and maxdx > self.clipgrad:
                dx *= self.clipgrad / maxdx
            x += dx
        else:
            log.warning("relax: reached max number of iterations (%d)", self.maxiter)
        return x

    def synthesize(self):
        """Compute the parameter trajectories.

        Returns a list of frames ``{'t': seconds, 'open': .., 'round': ..,
        'bilab': .., 'labden': .., 'dental': ..}`` at ``rate`` fps, each
        parameter clipped to [-1, 1]. Map them to a face rig with
        :mod:`lipsynt.rigs`.
        """
        n = len(self)
        tracks = {}
        for par in PARAMS:
            x = self.relax(self.trk[f"{par}.target"], self.trk[f"{par}.strength"])
            tracks[par] = np.clip(x, -1.0, 1.0)
        self.frames = [
            {"t": i / self.rate, **{p: float(tracks[p][i]) for p in PARAMS}}
            for i in range(n)
        ]
        return self.frames

    # ------------------------------------------------------------------
    # convenience

    def run(self, phones, offset=0.0, tail=0.5):
        """Synthesize from a list of ``(t0, t1, ups_symbol[, prominence])``.

        offset: seconds added to all times (negative = animation leads audio).
        tail:   seconds of silence appended after the last phone.
        """
        self.start()
        t1 = 0.0
        for ph in phones:
            t0, t1, sym = ph[:3]
            prom = ph[3] if len(ph) > 3 else 1.0
            t0 = max(0.0, t0 + offset)
            t1 = max(0.0, t1 + offset)
            self.add_phone(t0, t1, sym, prom)
        self.add_phone(t1, t1 + tail, "_s")
        self.end()
        return self.synthesize()
