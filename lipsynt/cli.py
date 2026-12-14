"""Command line interface: transcription/audio -> lip animation files."""

import argparse
import logging
import os
import sys

from . import io
from .model import LipSynt
from .rigs import RIGS, get_rig, register_rig

FORMATS = {
    # format: (file suffix, default rig)
    "csv": (".{rig}.csv", None),
    "json": (".{rig}.json", None),
    "furhat": (".gesture.json", "furhat"),
    "livelink": (".csv", "arkit"),
}


def find_transcription(path, recognizer_cache):
    """Return the transcription for an input file; run the recognizer on a
    .wav that has no sidecar .json/.lab/.pho."""
    root, ext = os.path.splitext(path)
    if ext.lower() != ".wav":
        return io.read_transcription(path)
    for side in (".json", ".pho", ".lab"):
        if os.path.exists(root + side):
            return io.read_transcription(root + side)
    if "rec" not in recognizer_cache:
        try:
            from .recognize import PhoneRecognizer
        except ImportError as e:  # pragma: no cover
            sys.exit(f"{path}: no transcription found and recognizer unavailable ({e}).\n"
                     "Install with: pip install 'lipsynt[recognize]'")
        recognizer_cache["rec"] = PhoneRecognizer()
    import json
    meta = recognizer_cache["rec"].recognize_file(path)
    with open(root + ".json", "w") as f:
        json.dump(meta, f, indent=4)
    return io.read_transcription(root + ".json")


def load_rig_file(path):
    """Load ``RIG`` from a Python file and register it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("lipsynt_user_rig", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    register_rig(mod.RIG)
    return mod.RIG


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="lipsynt",
        description="Generate lip animation from time-aligned phones (or audio).")
    ap.add_argument("inputs", nargs="+",
                    help=".json/.lab/.pho transcriptions, or .wav (uses a sidecar "
                         "transcription with the same name, or runs the recognizer)")
    ap.add_argument("-f", "--format", choices=FORMATS, default="csv",
                    help="output format (default: csv)")
    ap.add_argument("-r", "--rig", default=None,
                    help=f"rig mapping: {', '.join(RIGS)} or one defined by --rig-file "
                         "(default: params for csv/json, furhat for furhat, arkit for livelink)")
    ap.add_argument("-R", "--rig-file", default=None,
                    help="Python file defining RIG = lipsynt.Rig(...); selected unless --rig is given")
    ap.add_argument("-o", "--outdir", default=None, help="output directory (default: next to input)")
    ap.add_argument("--alphabet", default=None,
                    help="phone alphabet of the input: IPA, ARPA, MTM, STA, UPS, polly "
                         "(default: detected from the file format)")
    ap.add_argument("--rate", type=float, default=30, help="frame rate (default: 30)")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="seconds added to phone times; negative makes the animation lead "
                         "(the Furhat experiments used -0.2)")
    ap.add_argument("--effort", type=float, default=1.0,
                    help="global articulatory effort: >1 hyper-, <1 hypo-articulation "
                         "(sets both --global-scale and --global-weight)")
    ap.add_argument("--global-scale", type=float, default=None, help="vowel target amplitude multiplier")
    ap.add_argument("--global-weight", type=float, default=None, help="target strength multiplier")
    ap.add_argument("--jaw-scale", type=float, default=None, help="jaw (open) target scale")
    ap.add_argument("--lip-scale", type=float, default=None, help="rounding target scale")
    ap.add_argument("--cons-scale", type=float, default=None, help="consonant target scale")
    ap.add_argument("--no-prominence", action="store_true", help="ignore prominence values")
    ap.add_argument("--phonedef", default=None, help="phone definition CSV (default: built-in)")
    ap.add_argument("--background", default=None,
                    help="livelink: CSV supplying values for channels not driven by the rig")
    ap.add_argument("-p", "--plot", action="store_true", help="show a plot of the parameter tracks")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s: %(message)s")

    suffix, default_rig = FORMATS[args.format]
    if args.rig_file:
        default_rig = load_rig_file(args.rig_file).name
    try:
        rig = get_rig(args.rig or default_rig or "params")
    except ValueError as e:
        ap.error(str(e))
    if args.format == "furhat" and rig.name != "furhat":
        ap.error("--format furhat requires --rig furhat")

    ls = LipSynt(args.phonedef, rate=args.rate)
    scale = dict(rig.scale)
    for key, val in (("jaw", args.jaw_scale), ("lips", args.lip_scale),
                     ("consonants", args.cons_scale)):
        if val is not None:
            scale[key] = val
    ls.set_scale(**scale)
    ls.global_scale = args.global_scale if args.global_scale is not None else args.effort
    ls.global_weight = args.global_weight if args.global_weight is not None else args.effort

    background = io.read_livelink_csv(args.background) if args.background else None
    cache = {}
    for path in args.inputs:
        phones, alphabet = find_transcription(path, cache)
        phones = io.to_ups(phones, args.alphabet or alphabet, ls.phonedef)
        if args.no_prominence:
            phones = [(t0, t1, s, 1.0) for t0, t1, s, _ in phones]
        frames = ls.run(phones, offset=args.offset)
        anim = rig.animate(frames)

        root = os.path.splitext(path)[0]
        if args.outdir:
            os.makedirs(args.outdir, exist_ok=True)
            root = os.path.join(args.outdir, os.path.basename(root))
        out = root + suffix.format(rig=rig.name)
        if args.format == "csv":
            io.write_table(out, anim)
        elif args.format == "json":
            io.write_json(out, anim, ls.rate)
        elif args.format == "furhat":
            io.write_furhat_gesture(out, anim)
        elif args.format == "livelink":
            io.write_livelink_csv(out, anim, background)
        print(out)

        if args.plot:
            import matplotlib.pyplot as plt
            from .plot import plot
            plt.figure(figsize=(10, 3))
            plot(ls)
            plt.title(os.path.basename(path))
            plt.tight_layout()
            plt.show()


if __name__ == "__main__":
    main()
