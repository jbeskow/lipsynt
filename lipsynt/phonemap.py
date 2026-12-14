"""Mapping between phonetic alphabets using the table in ``data/unimap.tsv``.

Columns in the table: IPA, UPS, ARPA, MTM, STA, isvowel, en_example.
LipSynt's phone definitions use UPS symbols, so input transcriptions are
mapped to UPS before synthesis.
"""

import csv
import logging
from importlib import resources

log = logging.getLogger(__name__)


def _default_mapfile():
    return resources.files("lipsynt").joinpath("data/unimap.tsv")


class PhoneMap:
    """Map symbols from one alphabet (column) to another.

    stripchars: characters stripped from both ends of an input symbol before
    lookup (e.g. stress digits and length marks: ``"012:"``).
    """

    def __init__(self, frombet, tobet, mapfile=None, stripchars=""):
        self.m = {}
        self.stripchars = stripchars
        mapfile = mapfile or _default_mapfile()
        with open(mapfile, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for col in (frombet, tobet):
                if col not in reader.fieldnames:
                    raise ValueError(f"alphabet {col!r} not in {mapfile}")
            for row in reader:
                src, dst = row[frombet], row[tobet]
                if src and dst:
                    self.m[src] = dst

    def normalize(self, sym):
        sym = sym.replace("ː", ":").replace("ɡ", "g")
        if self.stripchars:
            sym = sym.strip(self.stripchars)
        return sym

    def exists(self, sym):
        return self.normalize(sym) in self.m

    def map(self, sym, default=None):
        """Return the mapped symbol, or ``default`` if there is no mapping."""
        return self.m.get(self.normalize(sym), default)
