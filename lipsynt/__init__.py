"""LipSynt: training-free articulatory lip-sync with controllable effort.

Gustafson, Székely & Beskow (2023). Generation of speech and facial
animation with controllable articulatory effort for amusing conversational
characters. IVA '23. https://doi.org/10.1145/3570945.3607289
"""

from .model import LipSynt, PARAMS, DIPHTHONGS, load_phonedef
from .rigs import Rig, RIGS, get_rig, register_rig
from .io import read_transcription, to_ups

__version__ = "2.0.0"
__all__ = ["LipSynt", "PARAMS", "DIPHTHONGS", "load_phonedef", "Rig", "RIGS",
           "get_rig", "register_rig", "read_transcription", "to_ups"]
