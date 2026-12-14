"""Play wav files with LipSynt gestures on a Furhat robot (or the virtual Furhat).

Generate the gestures first:   lipsynt -f furhat --offset -0.2 examples/*.wav
Serve the audio, e.g.:         python -m http.server 8000
Then:                          python scripts/furhat_play.py --url http://localhost:8000/ examples/*.wav

Requires: pip install furhat-remote-api
"""

import argparse
import json
import os
import time

from furhat_remote_api import FurhatRemoteAPI

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("wavfiles", nargs="+")
ap.add_argument("--host", default="localhost", help="Furhat remote API host")
ap.add_argument("--url", default="",
                help="URL prefix the robot fetches the wav from (default: file: URL of the local path)")
ap.add_argument("--audio-lag", type=float, default=0.0, help="delay between gesture and audio start (s)")
ap.add_argument("--pause", type=float, default=0.5, help="pause between files (s)")
ap.add_argument("--builtin", action="store_true", help="use Furhat's built-in lipsync instead (baseline)")
args = ap.parse_args()

furhat = FurhatRemoteAPI(args.host)
for wav in args.wavfiles:
    url = args.url + wav if args.url else "file:" + os.path.abspath(wav)
    if not args.builtin:
        with open(os.path.splitext(wav)[0] + ".gesture.json") as f:
            furhat.gesture(body=json.load(f), blocking=False)
        time.sleep(args.audio_lag)
    print(wav)
    furhat.say(url=url, lipsync=args.builtin, blocking=True)
    time.sleep(args.pause)
