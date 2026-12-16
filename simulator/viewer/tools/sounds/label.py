"""Tell the racket's hits from the table's bounces in the rally recordings.

usage: python3 -I label.py HITS.json OUT.json [RAW_DIR PNG_DIR]

In a rally the two alternate, and the rhythm tells which is which: from a racket to the bounce
on the other side the ball crosses the table (0.3–0.9 s), from a bounce to the next racket it
only rises and comes down a little (0.1–0.45 s); a serve bounces twice, on its own side first.
A Viterbi path over {racket, table} scores each gap by that rhythm, then by how alike the hits
of each kind sound in that recording (learned from the path itself, three rounds), and each
hit's confidence is how much worse the best path gets when that hit is forced to the other kind.
"""
import json
import math
import sys

import numpy as np

RALLIES = ["265041", "235225", "242044", "145301", "594450", "529788"]
R, T = 0, 1


def lnorm(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))


def gap_ll(prev, cur, g):
    if prev == R and cur == T:  # across the table, or a serve's first bounce on its own side
        return math.log(0.8 * math.exp(lnorm(g, 0.55, 0.14)) + 0.2 * math.exp(lnorm(g, 0.17, 0.05)) + 1e-300)
    if prev == T and cur == R:  # the ball rises off the table and is hit
        return lnorm(g, 0.26, 0.09)
    if prev == T and cur == T:  # a serve: its own side, then the other
        return lnorm(g, 0.45, 0.12)
    return lnorm(g, 0.5, 0.3)  # racket to racket: hardly ever


TRANS = {(R, T): math.log(0.95), (R, R): math.log(0.05), (T, R): math.log(0.85), (T, T): math.log(0.15)}


def feats(h):
    b = h["bands"]
    return np.array([math.log2(max(h["fpeak"], 50)), math.log2(max(h["centroid"], 50)), b[1], b[2], b[3] + b[4], math.log2(max(h["decay20"], 0.002))])


def viterbi(hits, spec, force=None):
    n = len(hits)
    score = np.full((n, 2), -1e18)
    back = np.zeros((n, 2), dtype=int)
    for c in (R, T):
        if force and force[0] == 0 and force[1] != c:
            continue
        score[0, c] = math.log(0.6 if c == R else 0.4) + spec[0][c]
    for i in range(1, n):
        g = hits[i]["t"] - hits[i - 1]["t"]
        for c in (R, T):
            if force and force[0] == i and force[1] != c:
                continue
            best, arg = -1e18, 0
            for p in (R, T):
                v = score[i - 1, p] + TRANS[(p, c)] + gap_ll(p, c, g)
                if v > best:
                    best, arg = v, p
            score[i, c] = best + spec[i][c]
            back[i, c] = arg
    c = int(np.argmax(score[-1]))
    total = float(score[-1, c])
    path = [c]
    for i in range(n - 1, 0, -1):
        c = int(back[i, c])
        path.append(c)
    return path[::-1], total


def sequences(hits, max_gap=1.0):
    seqs, cur = [], []
    for h in hits:
        if cur and h["t"] - cur[-1]["t"] > max_gap:
            seqs.append(cur)
            cur = []
        cur.append(h)
    if cur:
        seqs.append(cur)
    return seqs


def label_recording(hits, noise_db):
    lv = np.array([h["level_db"] for h in hits])
    strong = np.median(lv[lv > np.percentile(lv, 40)]) if len(lv) else 0
    keep = [h for h in hits if h["level_db"] > strong - 14 and h["level_db"] - noise_db > 18]
    seqs = [s for s in sequences(keep) if len(s) >= 3]
    model = None
    for rnd in range(4):
        out = []
        for s in seqs:
            if model is None:
                spec = [[0.0, 0.0] for _ in s]
            else:
                spec = []
                for h in s:
                    f = feats(h)
                    spec.append([0.5 * float(np.sum([lnorm(f[k], model[c][0][k], model[c][1][k]) for k in range(len(f))])) for c in (R, T)])
            path, total = viterbi(s, spec)
            conf = []
            for i in range(len(s)):
                _, alt = viterbi(s, spec, force=(i, 1 - path[i]))
                conf.append(total - alt)
            out.append((s, path, conf))
        # what each kind sounds like in this recording, from the confident ones
        model = {}
        for c in (R, T):
            F = np.array([feats(h) for s, p, cf in out for h, l, q in zip(s, p, cf) if l == c and q > 2])
            if len(F) < 3:
                F = np.array([feats(h) for s, p, cf in out for h, l in zip(s, p) if l == c])
            model[c] = (F.mean(0), np.maximum(F.std(0), np.array([0.25, 0.25, 0.08, 0.08, 0.08, 0.4])))
    return out, model


def main():
    hits = json.load(open(sys.argv[1]))
    res = {}
    for rid in RALLIES:
        rec = hits[rid]
        hs = rec["hits"]
        if rid == "529788":
            hs = [h for h in hs if h["t"] < 10.5]  # after that the ball is on the tiled floor
        out, model = label_recording(hs, rec["noise_db"])
        labelled = []
        for s, p, cf in out:
            for h, l, q in zip(s, p, cf):
                labelled.append(dict(t=h["t"], kind="racket" if l == R else "table", conf=q))
        res[rid] = labelled
        nR = sum(1 for x in labelled if x["kind"] == "racket")
        nT = len(labelled) - nR
        print(f"== {rid}: {nR} racket, {nT} table, confident (>4): {sum(1 for x in labelled if x['conf'] > 4)}")
        names = ["log2 fpeak", "log2 centroid", "300-1k", "1k-3k", ">3k", "log2 decay"]
        for c, nm in ((R, "racket"), (T, "table")):
            m, s = model[c]
            print(f"   {nm:6}: " + ", ".join(f"{names[k]} {m[k]:.2f}±{s[k]:.2f}" for k in range(len(m))) + f"  (fpeak ~{2 ** m[0]:.0f} Hz, centroid ~{2 ** m[1]:.0f} Hz)")
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    if len(sys.argv) > 4:
        sys.path.insert(0, __file__.rsplit("/", 1)[0])
        import analyse  # noqa: E402

        raw, pngd = sys.argv[3], sys.argv[4]
        for rid in RALLIES:
            x = np.fromfile(f"{raw}/{rid}.f32", dtype="<f4").astype(np.float64)
            dur = len(x) / 48000
            marks = [h["t"] for h in res[rid]]
            labels = [h["kind"] if h["conf"] > 4 else "?" for h in res[rid]]
            for k, t0 in enumerate(np.arange(0, min(dur, 30.0), 10.0)):
                analyse.spectrogram_png(f"{pngd}/lab_{rid}_{k:02d}.png", x, t0, min(dur, t0 + 10.0), marks, labels)


if __name__ == "__main__":
    main()
