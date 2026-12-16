"""The soundtrack of a mocap clip: every racket touch and bounce in events.json (written by
mocap_serve.py final) sounded from the simulator's recorded impacts (the simulator's
viewer/app/assets/sounds: cut from real table tennis recordings on Freesound, CC0), each picked and
as loud as the simulator's sound.js picks it (a soft serve a soft touch, a loop a hard one, a fast
bounce a loud one, never the same one twice running), with a little of a hall's echo. A slowed clip
keeps each sound at its own speed and only places it later.

  python3 -I scripts/mocap/soundtrack.py EVENTS.json OUT.wav T0 SLOW DURATION [T_MAX]
the event at serve time t sounds at (t - T0) * SLOW seconds into OUT.wav, which lasts DURATION
seconds; events after T_MAX (serve time) are left out
"""
import json
import os
import sys
import wave

import numpy as np

BANK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "simulator", "viewer", "app", "assets", "sounds")
LOUD = {"racket": 1.25, "table": 1.9, "floor": 0.95}
HARD = {"smash": 0.25, "flick": 0.15, "loop": 0.12, "drive": 0.08, "serve": 0.0, "push": -0.22}
PRE = 0.002                     # each recording starts this long before its knock
VOLUME = 0.9
ECHO = [(0.009, 0.5), (0.017, 0.32), (0.026, 0.25), (0.038, 0.18), (0.055, 0.12)]
WET = 0.12
RATE = 48000


def clamp(x, a, b):
    return min(b, max(a, x))


def load_bank():
    meta = json.load(open(os.path.join(BANK, "bank.json")))
    with wave.open(os.path.join(BANK, meta["file"])) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        rate = w.getframerate()
    bank = {}
    for i, s in enumerate(meta["sounds"]):
        bank.setdefault(s["kind"], []).append(dict(id=i, strength=s["strength"], clip=data[s["start"]:s["start"] + s["length"]]))
    for v in bank.values():
        v.sort(key=lambda r: r["strength"])
    return bank, rate


class Mixer:
    def __init__(self, bank, duration):
        self.bank = bank
        self.out = np.zeros(int(duration * RATE) + 1)
        self.last = {}
        self.n = 0

    def pick(self, kind, u):
        """The nearest in strength, never the one that kind played last."""
        for r in sorted(self.bank[kind], key=lambda r: abs(r["strength"] - u)):
            if r["id"] != self.last.get(kind):
                self.last[kind] = r["id"]
                return r

    def clip(self, at, rec, gain):
        x = rec["clip"]
        # a little higher or lower each time, as the simulator plays them
        self.n += 1
        k = 1 + 0.035 * ((self.n * 0.618034) % 1 * 2 - 1)
        n = int(len(x) / k)
        x = np.interp(np.arange(n) * k, np.arange(len(x)), x)
        i = int(round((at - PRE) * RATE))
        if i < 0:
            x, i = x[-i:], 0
        j = min(len(self.out), i + len(x))
        self.out[i:j] += gain * x[:j - i]

    def sound(self, e, at):
        if e["what"] == "racket":
            hit = clamp((0.4 * e["vin"] + 0.8 * e["speed"]) / 22, 0.06, 1.35)
            rec = self.pick("racket", clamp((hit - 0.12) / 0.95 + HARD.get(e["kind"], 0), 0, 1))
            self.clip(at, rec, LOUD["racket"] * (0.08 + 0.92 * min(1, hit) ** 1.5))
        elif e["what"] == "bounce":
            s = clamp(abs(e["v"][2]) / 5, 0.05, 1.4)
            rec = self.pick("table", clamp((s - 0.15) / 1.0, 0, 1))
            self.clip(at, rec, LOUD["table"] * (0.08 + 0.92 * min(1.1, s) ** 1.3))
        elif e["what"] == "floor":
            s = clamp(abs(e["v"][2]) / 5, 0.03, 1.2)
            rec = self.pick("floor", clamp(s, 0, 1))
            self.clip(at, rec, LOUD["floor"] * (0.05 + 0.95 * min(1, s) ** 1.4))

    def finish(self):
        y = self.out.copy()
        for d, g in ECHO:
            i = int(d * RATE)
            y[i:] += WET * g * self.out[:-i]
        y *= VOLUME
        peak = np.abs(y).max()
        if peak > 0.708:                 # -3 dB
            y *= 0.708 / peak
        return y


def main():
    events, out, t0, slow, duration = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    t_max = float(sys.argv[6]) if len(sys.argv) > 6 else float("inf")
    bank, rate = load_bank()
    assert rate == RATE
    mx = Mixer(bank, duration)
    for e in json.load(open(events))["events"]:
        if e["t"] <= t_max:
            at = (e["t"] - t0) * slow
            mx.sound(e, at)
            print("%6.3f s: %s" % (at, e["what"] + (" (%s)" % e["kind"] if "kind" in e else "")))
    y = mx.finish()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    print("wrote %s (%.2f s)" % (out, duration))


if __name__ == "__main__":
    main()
