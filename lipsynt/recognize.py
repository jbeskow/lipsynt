"""Phone recognition + prominence estimation from audio.

Uses the multilingual wav2vec2 phone recognizer
``facebook/wav2vec2-xlsr-53-espeak-cv-ft`` (IPA output, 50 frames/s) and
WebRTC VAD to mark silence. Prominence is estimated per vowel from
energy x duration.

Requires the optional dependencies: ``pip install lipsynt[recognize]``.
"""

import json
import logging

import numpy as np

log = logging.getLogger(__name__)

MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"

# vowel symbols the model may output (used for the prominence estimate)
VOWELS = set("""
ə a i ɛ e ɪ o ɐ ʊ iː ʌ u æ aɪ ɔ ɑː ɚ eɪ uː y ɑ̃ oʊ ᵻ eː aʊ oː ɔ̃ ɜ ɑ əl ɜː ɔː ɑːɹ ɛ̃ ɔːɹ aː
œ ø oːɹ yː iə ɛː œ̃ ɔø ɨ ɛɹ ɪɹ ɔɪ ʊɹ iɜ øː əɜ oɪ ɯ e̞ aɪɚ ʉ aɪə oɜ iɛɜ uɜ uoɜ ɑɜ ɵ aɜ ɑɨ
eʊ ɐ̃ ä ɒ uɨ əɪ yɜ aiɜ ɐ̃ʊ̃ yæɜ ɨː iouɜ ũ onɡɜ aɨ ɔɨ ɑuɜ o̞ yɛɜ əʊ eiɜ ɯᵝ iɑɜ ɨu uəɜ əɨ
uaɜ ɪu i̪ɜ æi ai ueiɜ æː ɛɪ eə ie au uo ʊə yiɜ uaiɜ ã ẽː ɛʊ yi yuɜ æiː ɐɐ ui ẽ ää iːː ɪː
œː øi ɪuː ɯɯ ɵː õ ĩ eɑ iʊ e̞e̞ o̞o̞ ɯᵝɯᵝ
""".split())


class PhoneRecognizer:
    rate = 50  # model output frames per second

    def __init__(self, device="cpu"):
        from transformers import AutoModelForCTC, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModelForCTC.from_pretrained(MODEL).to(device)

    @staticmethod
    def _normalize_audio(fs, y, newfs=16000):
        import scipy.signal as sig

        if y.ndim > 1:
            y = y.mean(axis=1)
        if fs != newfs:
            y = sig.resample(y, int(len(y) * newfs / fs))
        return newfs, y

    @staticmethod
    def _vad(fs, y, framelen=0.02):
        """Voice activity per frame (framelen must be 0.01, 0.02 or 0.03 s)."""
        import webrtcvad

        vad = webrtcvad.Vad(3)
        n = int(fs * framelen)
        # 10 leading dummy frames: the VAD is unstable initially
        y2 = np.hstack((np.zeros(n * 10, dtype=np.int16), y.astype(np.int16)))
        out = [vad.is_speech(y2[i:i + n].tobytes(), fs) for i in range(0, len(y2) - n + 1, n)]
        return out[10:]

    def recognize_file(self, wavfile, prominence=True):
        from scipy.io import wavfile as wf

        fs, y = wf.read(wavfile)
        return self.recognize(fs, y, prominence)

    def recognize(self, fs, y, prominence=True):
        """Return ``{"labels": [[t0, t1, ipa], ...], "prominence": [...]}``."""
        import torch

        fs, y = self._normalize_audio(fs, y)
        inputs = self.processor(y.astype("float32"), sampling_rate=fs, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(inputs.input_values.to(self.device)).logits
        ids = torch.argmax(logits, dim=-1)
        recframes = self.processor.batch_decode(ids[0], output_char_offsets=True)["char_offsets"]

        # frame-wise phone sequence; silence where VAD says no speech
        seq, current = [], ""
        for rec, voiced in zip(recframes, self._vad(fs, y, 0.02)):
            token = "".join(x["char"] for x in rec)
            if token != "<pad>":
                current = token
            seq.append(current if voiced else "sil")
        # fill leading blanks backwards
        current = ""
        for i in reversed(range(len(seq))):
            if seq[i]:
                current = seq[i]
            else:
                seq[i] = current
        seq.append("__END__")

        labels, start, last = [], 0, seq[0] if seq else ""
        for i, ph in enumerate(seq):
            if ph != last:
                labels.append([start / self.rate, i / self.rate, last])
                start, last = i, ph

        result = {"labels": labels}
        if prominence:
            result["prominence"] = self.prominence(fs, y, labels)
        return result

    @staticmethod
    def prominence(fs, y, labels, fps=100):
        """Vowel prominence ~ median RMS (dB-ish) x duration, rescaled to [0.9, 2.4].

        Non-vowels get 1.0.
        """
        import librosa

        rms = 10 * np.log(librosa.feature.rms(y=y.astype(float), hop_length=fs // fps))[0]
        raw = []
        for t0, t1, lab in labels:
            if lab in VOWELS:
                i0, i1 = int(t0 * fps), int(t1 * fps)
                raw.append(np.median(rms[i0:i1]) * (t1 - t0))
            else:
                raw.append(0.0)
        pos = [p for p in raw if p > 0]
        if not pos:
            return [1.0] * len(raw)
        pmax, pmin = max(pos), min(pos)
        span = (pmax - pmin) or 1.0
        return [1.5 * ((p - pmin) / span + 0.6) if p > 0 else 1.0 for p in raw]


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Recognize phones in wav files -> .json")
    ap.add_argument("wavfiles", nargs="+")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    rec = PhoneRecognizer(args.device)
    for w in args.wavfiles:
        out = w.rsplit(".", 1)[0] + ".json"
        with open(out, "w") as f:
            json.dump(rec.recognize_file(w), f, indent=4)
        print(out)


if __name__ == "__main__":
    main()
