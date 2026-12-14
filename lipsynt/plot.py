"""Plot parameter tracks with their targets and phone labels (needs matplotlib)."""

import matplotlib.pyplot as plt

from .model import PARAMS
from .phonemap import PhoneMap

COLORS = {"open": "red", "round": "green", "bilab": "blue", "labden": "cyan", "dental": "orange"}
LEGEND = {"open": "jaw opening", "round": "retraction/rounding", "bilab": "bilabial",
          "labden": "labiodental", "dental": "dental"}


def plot(ls, params=PARAMS, ax=None, ipa=True):
    """Plot the synthesized tracks (lines) and targets (dots) of a LipSynt object."""
    ax = ax or plt.gca()
    to_ipa = PhoneMap("UPS", "IPA") if ipa else None
    t = [fr["t"] for fr in ls.frames]
    for par in params:
        ax.plot(t, [fr[par] for fr in ls.frames], color=COLORS[par], label=LEGEND[par])
        ax.plot(t, ls.trk[f"{par}.target"], "o", color=COLORS[par], markersize=2)
    for t0, t1, sym, _ in ls.labels:
        label = to_ipa.map(sym, sym) if to_ipa else sym
        ax.text((t0 + t1) / 2, -0.8, label, fontsize=11, ha="center")
        for x in (t0, t1):
            ax.axvline(x, color="lightgrey", linewidth=0.3)
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper left")
    return ax
