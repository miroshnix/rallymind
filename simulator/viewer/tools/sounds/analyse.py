"""Find the impacts in the recordings and describe each one.

usage: python3 -I analyse.py OUT.json RAW_DIR [PNG_DIR]

RAW_DIR holds <id>.f32: mono 48 kHz float32 decoded by ffmpeg from sounds_src/<id>/<id>.mp3.
For every impact it writes its time, the gaps to its neighbours, how strong and how bright it
is, how fast it dies away and how far above the recording's noise it stands. With PNG_DIR it
also draws each recording's spectrogram with the impacts marked, ten seconds a picture.
"""
import json
import os
import struct
import sys
import zlib

import numpy as np

RATE = 48000


def highpass(x, f0, rate=RATE):
    """Zero-phase high-pass: a smooth (fourth-order Butterworth-like) gain applied in one FFT."""
    n = 1 << int(np.ceil(np.log2(len(x) + 1)))
    X = np.fft.rfft(x, n)
    f = np.fft.rfftfreq(n, 1 / rate)
    g = 1 / np.sqrt(1 + (f0 / np.maximum(f, 1e-3)) ** 8)
    return np.fft.irfft(X * g, n)[: len(x)]


def box(e, w):
    """Moving mean of e over w samples, centred."""
    c = np.cumsum(np.concatenate([[0.0], e]))
    h = w // 2
    i = np.arange(len(e))
    a = np.clip(i - h, 0, len(e))
    b = np.clip(i + w - h, 0, len(e))
    return (c[b] - c[a]) / np.maximum(b - a, 1)


def onsets(x):
    """Times (samples) of the attacks: a jump of the 400 Hz+ energy over what came just before."""
    hp = highpass(x, 400.0)
    e = box(hp * hp, 48)  # 1 ms
    hop = 24
    E = e[::hop] + 1e-12
    dB = 10 * np.log10(E)
    floor = np.percentile(dB, 30)
    # what came before: the mean energy 25 ms to 4 ms back
    m = len(E)
    c = np.cumsum(np.concatenate([[0.0], E]))
    back0, back1 = int(0.025 * RATE / hop), int(0.004 * RATE / hop)
    idx = np.arange(m)
    a = np.clip(idx - back0, 0, m)
    b = np.clip(idx - back1, 0, m)
    before = (c[b] - c[a]) / np.maximum(b - a, 1) + 1e-12
    rise = dB - 10 * np.log10(before)
    cand = np.where((rise > 10) & (dB > floor + 14))[0]
    picks = []
    for k in cand:
        if picks and k - picks[-1][0] < int(0.03 * RATE / hop):
            if dB[k] > picks[-1][1]:
                picks[-1] = (picks[-1][0], dB[k], k)
            continue
        picks.append((k, dB[k], k))
    out = []
    for k0, _, _ in picks:
        s = k0 * hop
        w0, w1 = max(0, s - int(0.006 * RATE)), min(len(hp), s + int(0.008 * RATE))
        seg = np.abs(hp[w0:w1])
        if len(seg) == 0:
            continue
        thr = 0.2 * seg.max()
        first = w0 + int(np.argmax(seg > thr))
        out.append(first)
    return np.array(sorted(set(out))), hp, floor


def describe(x, hp, t0, floor_db):
    ms = RATE // 1000
    seg = x[t0 : t0 + 25 * ms]
    win = np.hanning(len(seg))
    S = np.abs(np.fft.rfft(seg * win, 4096)) ** 2
    f = np.fft.rfftfreq(4096, 1 / RATE)
    tot = S.sum() + 1e-20
    cen = float((S * f).sum() / tot)
    bands = [float(S[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in [(0, 300), (300, 1000), (1000, 3000), (3000, 8000), (8000, 24000)]]
    peak = float(np.abs(x[t0 : t0 + 10 * ms]).max())
    rms = float(np.sqrt(np.mean(x[t0 : t0 + 30 * ms] ** 2)))
    env = np.sqrt(box(x[t0 : t0 + 400 * ms] ** 2, ms) + 1e-20)
    ep = env[: 10 * ms].max()
    after = np.where(env[np.argmax(env[: 10 * ms]) :] < ep * 0.1)[0]
    decay = float(after[0] / RATE) if len(after) else 0.4
    # the strongest resonance in the first 25 ms, above 300 Hz
    sel = f > 300
    fpk = float(f[sel][np.argmax(S[sel])])
    return dict(centroid=cen, bands=bands, peak=peak, rms=rms, decay20=decay, fpeak=fpk, level_db=float(20 * np.log10(ep + 1e-12)))


def png(path, img):
    """Write an RGB uint8 image (h, w, 3) as PNG with the standard library only."""
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def spectrogram_png(path, x, t_from, t_to, marks, labels=None):
    hop, nfft = 240, 1024  # 5 ms columns
    a, b = int(t_from * RATE), min(len(x), int(t_to * RATE))
    cols = (b - a - nfft) // hop
    if cols <= 0:
        return
    win = np.hanning(nfft)
    frames = np.stack([x[a + i * hop : a + i * hop + nfft] * win for i in range(cols)])
    S = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9)[:, :400]  # up to ~18.75 kHz
    S = np.clip((S - (S.max() - 80)) / 80, 0, 1)
    img = (np.stack([S.T[::-1]] * 3, axis=-1) * 255).astype(np.uint8)
    img = np.repeat(img, 1, axis=0)
    h = img.shape[0]
    for i, t in enumerate(marks):
        c = int((t * RATE - a) / hop)
        if 0 <= c < cols:
            col = (255, 60, 60)
            if labels is not None:
                col = {"racket": (255, 60, 60), "table": (60, 160, 255), "floor": (80, 230, 80)}.get(labels[i], (255, 255, 0))
            img[: h // 8, c] = col
    # a tick every second
    for s in range(int(np.ceil(t_from)), int(t_to) + 1):
        c = int((s * RATE - a) / hop)
        if 0 <= c < cols:
            img[h - 12 :, c] = (255, 255, 255)
    png(path, img)


def main():
    out_json, raw_dir = sys.argv[1], sys.argv[2]
    png_dir = sys.argv[3] if len(sys.argv) > 3 else None
    report = {}
    for name in sorted(os.listdir(raw_dir)):
        if not name.endswith(".f32"):
            continue
        rid = name[:-4]
        x = np.fromfile(os.path.join(raw_dir, name), dtype="<f4").astype(np.float64)
        on, hp, floor_db = onsets(x)
        noise_db = float(10 * np.log10(np.percentile(box(x * x, 480), 20) + 1e-20))
        hits = []
        for i, s in enumerate(on):
            d = describe(x, hp, int(s), noise_db)
            d["t"] = float(s / RATE)
            d["gap_before"] = float((s - on[i - 1]) / RATE) if i > 0 else None
            d["gap_after"] = float((on[i + 1] - s) / RATE) if i + 1 < len(on) else None
            d["snr_db"] = d["level_db"] - noise_db
            hits.append(d)
        report[rid] = dict(duration=len(x) / RATE, noise_db=noise_db, peak=float(np.abs(x).max()), hits=hits)
        print(f"== {rid}: {len(x) / RATE:.1f} s, {len(hits)} impacts, noise {noise_db:.1f} dB, peak {np.abs(x).max():.3f}")
        for h in hits:
            gb = f"{h['gap_before']:.3f}" if h["gap_before"] is not None else "  -  "
            print(
                f"  {h['t']:7.3f} gap {gb:>6} lvl {h['level_db']:6.1f} snr {h['level_db'] - noise_db:5.1f} cen {h['centroid']:6.0f} "
                f"fpk {h['fpeak']:6.0f} dec {h['decay20'] * 1000:5.0f}ms bands " + " ".join(f"{b:.2f}" for b in h["bands"])
            )
        if png_dir:
            os.makedirs(png_dir, exist_ok=True)
            dur = len(x) / RATE
            for k, t0 in enumerate(np.arange(0, dur, 10.0)):
                spectrogram_png(os.path.join(png_dir, f"{rid}_{k:02d}.png"), x, t0, min(dur, t0 + 10.0), [h["t"] for h in hits])
    with open(out_json, "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
