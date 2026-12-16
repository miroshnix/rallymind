"""Cut the chosen impacts out of the recordings into one sound bank for the browser.

usage: python3 -I bank.py HITS.json LABELS.json RAW_DIR OUT_DIR [PNG]

Racket and table come from one session, 265041 (a rally in a carpeted basement, a condenser
microphone: dry, so the page's hall gives the room), the floor from the end of 529788 (the
ball hopping away on tiles). 634531 (a ball hopping on a floor) is left out: its hops are
faint, a wall echoes each 39 ms later, and the room or the rolling ball sounds between them
nearly as loud as the hop itself. Each impact is cut from 2 ms before its attack to before the
next one (at most 190 ms for racket and table, 170 ms for the floor: by 150 ms a racket's or
a table's sound is 50–60 dB down), faded in over 1 ms and out over its last 40 %, kept only
if nothing sounds before it or in its tail, and brought to the same peak; its strength is its
loudness among the impacts of its kind in its recording (0 the softest, 1 the hardest), so
the page can pick a soft one for a soft touch and set the loudness itself. All of them go one
after another into bank.wav (16-bit mono, 48 kHz) and bank.json says where each one is.

To build it again from the project's folder (numpy is needed; Blender's own Python has it):

    mkdir -p RAW
    for id in 265041 235225 242044 145301 594450 529788 634531 414461; do
      ffmpeg -i viewer/sounds_src/$id/$id.mp3 -ac 1 -ar 48000 -f f32le RAW/$id.f32; done
    python3 -I viewer/tools/sounds/analyse.py hits.json RAW
    python3 -I viewer/tools/sounds/label.py hits.json labels.json
    python3 -I viewer/tools/sounds/bank.py hits.json labels.json RAW viewer/app/assets/sounds
"""
import json
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse  # noqa: E402

RATE = 48000
PER_KIND = {"racket": 16, "table": 16, "floor": 10}
MAX_LEN = {"racket": 0.19, "table": 0.19, "floor": 0.17}
PEAK = 10 ** (-3 / 20)


def candidates(hits, labels):
    out = []
    # racket and table: one session, only the hits the rhythm and the sound agree on
    rec = hits["265041"]
    on = [h["t"] for h in rec["hits"]]
    for lab in labels["265041"]:
        if lab["conf"] <= 4:
            continue
        h = next(x for x in rec["hits"] if abs(x["t"] - lab["t"]) < 1e-6)
        out.append(dict(src="265041", kind=lab["kind"], h=h, onsets=on, noise=rec["noise_db"]))
    # the floor
    for rid, t0, t1 in (("529788", 10.6, 14.9),):
        rec = hits[rid]
        on = [h["t"] for h in rec["hits"]]
        for i, h in enumerate(rec["hits"]):
            if not (t0 <= h["t"] <= t1):
                continue
            # the wall's echo 39 ms after a louder hop is not a hop
            if i > 0 and h["t"] - rec["hits"][i - 1]["t"] < 0.05 and h["level_db"] < rec["hits"][i - 1]["level_db"]:
                continue
            out.append(dict(src=rid, kind="floor", h=h, onsets=on, noise=rec["noise_db"]))
    return out


def cut(x, c):
    h = c["h"]
    t0 = h["t"]
    nxt = [t for t in c["onsets"] if t > t0 + 0.004]
    gap = (nxt[0] - t0) if nxt else 1.0
    length = min(MAX_LEN[c["kind"]], gap - 0.008)
    a = int((t0 - 0.002) * RATE)
    b = int((t0 + length) * RATE)
    if a < 0 or b > len(x) or length < 0.07:
        return None, gap
    seg = x[a:b].copy()
    pre = x[max(0, a - int(0.06 * RATE)) : a]
    fi = int(0.001 * RATE)
    seg[:fi] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fi))
    fo = int(len(seg) * 0.4)
    seg[-fo:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo))
    peak = np.abs(seg).max()
    pre_db = 20 * np.log10((np.sqrt(np.mean(pre**2)) if len(pre) else 0) + 1e-9) - 20 * np.log10(peak + 1e-9)
    c["pre_db"] = float(pre_db)
    # nothing else may sound in its tail: no window 60 ms on louder than 22 dB under its attack
    w = int(0.01 * RATE)
    att = np.sqrt(np.mean(seg[:w] ** 2))
    tail = [np.sqrt(np.mean(seg[i : i + w] ** 2)) for i in range(int(0.06 * RATE), len(seg) - w, w)]
    c["tail_db"] = float(20 * np.log10((max(tail) if tail else 0) + 1e-9) - 20 * np.log10(att + 1e-9))
    return seg / peak * PEAK, gap


def main():
    hits = json.load(open(sys.argv[1]))
    labels = json.load(open(sys.argv[2]))
    raw, out_dir = sys.argv[3], sys.argv[4]
    png = sys.argv[5] if len(sys.argv) > 5 else None
    audio = {rid: np.fromfile(os.path.join(raw, f"{rid}.f32"), dtype="<f4").astype(np.float64) for rid in ("265041", "529788")}
    cands = candidates(hits, labels)
    for c in cands:
        c["seg"], c["gap"] = cut(audio[c["src"]], c)
        c["snr"] = c["h"]["level_db"] - c["noise"]
    good = [c for c in cands if c["seg"] is not None and c["snr"] > (20 if c["kind"] == "floor" else 30) and c.get("pre_db", 0) < -24 and c.get("tail_db", 0) < (-15 if c["kind"] == "floor" else -22)]
    # strength: loudness among the impacts of the same kind in the same recording
    for kind in PER_KIND:
        for src in {c["src"] for c in good if c["kind"] == kind}:
            grp = [c for c in good if c["kind"] == kind and c["src"] == src]
            lv = np.array([c["h"]["level_db"] for c in grp])
            order = lv.argsort().argsort()
            for c, r in zip(grp, order):
                c["strength"] = float(r / max(1, len(grp) - 1))
    bank = []
    for kind, n in PER_KIND.items():
        grp = sorted([c for c in good if c["kind"] == kind], key=lambda c: c["strength"])
        if not grp:
            continue
        chosen = []
        for q in np.linspace(0.02, 0.98, n):
            # the cleanest near this strength that is not taken yet
            near = sorted([c for c in grp if c not in chosen], key=lambda c: abs(c["strength"] - q) * 40 - min(c["snr"], 60) * 0.05 - min(c["gap"], 0.4) * 5)
            if near:
                chosen.append(near[0])
        bank += sorted(chosen, key=lambda c: c["strength"])
    os.makedirs(out_dir, exist_ok=True)
    gap = np.zeros(int(0.02 * RATE))
    pcm, entries, pos = [], [], 0
    for c in bank:
        seg = c["seg"]
        h = c["h"]
        entries.append(
            dict(
                kind=c["kind"],
                start=pos,
                length=len(seg),
                strength=round(c["strength"], 3),
                brightness=round(h["centroid"]),
                resonance=round(h["fpeak"]),
                level_db=round(h["level_db"], 1),
                src=c["src"],
                t=round(h["t"], 3),
            )
        )
        pcm += [seg, gap]
        pos += len(seg) + len(gap)
    data = np.concatenate(pcm)
    with wave.open(os.path.join(out_dir, "bank.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())
    with open(os.path.join(out_dir, "bank.json"), "w") as fh:
        json.dump(dict(file="bank.wav", rate=RATE, sounds=entries), fh, indent=1)
    size = os.path.getsize(os.path.join(out_dir, "bank.wav"))
    print(f"bank.wav {size / 1024:.0f} KB, {len(entries)} sounds, {pos / RATE:.2f} s")
    for kind in PER_KIND:
        e = [x for x in entries if x["kind"] == kind]
        pool = len([c for c in good if c["kind"] == kind])
        print(f"  {kind:6} {len(e):2} of {pool:3} clean: " + " ".join(f"{x['src'][:3]}@{x['t']:.2f}({x['strength']:.2f},{x['length'] / RATE * 1000:.0f}ms)" for x in e))
    if png:
        # every sound's spectrogram side by side, in the bank's order
        cols = []
        for c in bank:
            s = c["seg"]
            nfft, hop = 512, 96
            fr = [s[i : i + nfft] * np.hanning(nfft) for i in range(0, len(s) - nfft, hop)]
            S = 20 * np.log10(np.abs(np.fft.rfft(np.array(fr), axis=1)) + 1e-9)[:, :200]
            S = np.clip((S + 80) / 80, 0, 1).T[::-1]
            img = np.zeros((200, 150))
            img[:, : min(150, S.shape[1])] = S[:, :150]
            cols.append(img)
            cols.append(np.ones((200, 3)) * (0.6 if c["kind"] == "racket" else 0.3 if c["kind"] == "table" else 0.9))
        im = (np.stack([np.hstack(cols)] * 3, -1) * 255).astype(np.uint8)
        analyse.png(png, im)


if __name__ == "__main__":
    main()
