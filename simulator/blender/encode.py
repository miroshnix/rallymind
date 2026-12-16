#!/usr/bin/env python3
"""The frames replay_bl.py rendered, as video: one MP4 per point with the score, a caption for
each stroke and the result, and all of them joined into one reel.

    python3 encode.py OUT_DIR [REEL.mp4]

OUT_DIR is replay_bl.py's: a folder pNN per point with f_0001.png ... and overlay.json.
"""
import json
import os
import subprocess
import sys

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
COLOURS = ["0x4f9dff", "0xff6a5c"]          # the viewer's: player A blue, player B red


def esc(value):
    """A value for a filter option: the filtergraph's special characters escaped."""
    for ch in ("\\", ":", "'", ",", "[", "]", ";"):
        value = value.replace(ch, "\\" + ch)
    return value


class Texts:
    """drawtext reads its text from files: no quoting of the text itself."""

    def __init__(self, folder):
        self.folder = folder
        self.n = 0
        os.makedirs(folder, exist_ok=True)

    def __call__(self, text):
        self.n += 1
        path = os.path.join(self.folder, "t%03d.txt" % self.n)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return esc(path)


def text(texts, s, x, y, size, colour="white", bold=False, extra=""):
    font = BOLD if bold else FONT
    return (f"drawtext=fontfile={esc(font)}:textfile={texts(s)}:expansion=none:x={x}:y={y}"
            f":fontsize={size}:fontcolor={colour}{extra}")


def filters(o, texts):
    s = o["height"] / 1080.0

    def px(v):
        return int(round(v * s))

    f = []
    # the score: a mark in the player's colour, the name, games won, points in this game
    x0, y0, row = px(40), px(36), px(52)
    width = px(620)
    f.append(f"drawbox=x={x0}:y={y0}:w={width}:h={2 * row + px(20)}:color=black@0.55:t=fill")
    for i in range(2):
        y = y0 + px(10) + i * row
        f.append(f"drawbox=x={x0 + px(16)}:y={y + px(10)}:w={px(10)}:h={row - px(20)}:color={COLOURS[i]}:t=fill")
        f.append(text(texts, o["names"][i], x0 + px(44), y + px(10), px(32)))
        if o["server"] == i:
            f.append(f"drawbox=x={x0 + width - px(146)}:y={y + row // 2 - px(5)}:w={px(10)}:h={px(10)}:color=0xffb22e:t=fill")
        f.append(text(texts, str(o["games"][i]), x0 + width - px(112), y + px(10), px(32), colour="0xa3acb9"))
        # the score before the point, and the winner's point added once it is decided
        if o["winner"] == i:
            f.append(text(texts, str(o["score"][i]), x0 + width - px(56), y + px(10), px(32), bold=True,
                          extra=f":enable='lt(t,{o['t_result']:.3f})'"))
            f.append(text(texts, str(o["score"][i] + 1), x0 + width - px(56), y + px(10), px(32), bold=True,
                          colour="0xffb22e", extra=f":enable='gte(t,{o['t_result']:.3f})'"))
        else:
            f.append(text(texts, str(o["score"][i]), x0 + width - px(56), y + px(10), px(32), bold=True))
    # which point this is
    f.append(text(texts, o["label"], x0 + px(12), y0 + 2 * row + px(48), px(26),
                  extra=f":box=1:boxcolor=black@0.45:boxborderw={px(10)}"))
    # a caption for each stroke while it is played, a drawtext a line (drawtext draws a box for
    # a line break)
    for a, b, cap in o["captions"]:
        lines = cap.split("\n")
        for j, line in enumerate(lines):
            size = px(34) if j == 0 else px(28)
            bottom = px(60) + (len(lines) - 1 - j) * px(50)
            f.append(text(texts, line, px(54), f"h-{bottom}-{size}", size, bold=j == 0,
                          extra=f":box=1:boxcolor=black@0.5:boxborderw={px(12)}"
                                f":enable='between(t,{a:.3f},{b:.3f})'"))
    # the result, once the point is decided
    f.append(text(texts, o["result"], "(w-tw)/2", f"h/2-th/2-{px(60)}", px(46), bold=True,
                  extra=f":box=1:boxcolor=black@0.6:boxborderw={px(20)}:enable='gte(t,{o['t_result']:.3f})'"))
    dur = o["frames"] / o["fps"]
    f.append(f"fade=t=in:st=0:d=0.3,fade=t=out:st={max(0.0, dur - 0.4):.3f}:d=0.4,format=yuv420p")
    return ",".join(f)


def encode_point(d):
    with open(os.path.join(d, "overlay.json"), encoding="utf-8") as f:
        o = json.load(f)
    frames = sorted(x for x in os.listdir(d) if x.startswith("f_") and x.endswith(".png"))
    if not frames:
        print("no frames in", d)
        return None
    first = int(frames[0][2:6])
    o["frames"] = len(frames)
    out = d.rstrip("/") + ".mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(o["fps"]), "-start_number", str(first),
           "-i", os.path.join(d, "f_%04d.png"), "-vf", filters(o, Texts(os.path.join(d, "text"))),
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", str(o["fps"]), "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    print("encoded", out, "(%d frames)" % len(frames))
    return out


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    root = os.path.abspath(sys.argv[1])
    reel = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(root, "reel.mp4")
    clips = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d) and name.startswith("p") and os.path.exists(os.path.join(d, "overlay.json")):
            c = encode_point(d)
            if c:
                clips.append(c)
    if len(clips) > 1:
        lst = os.path.join(root, "clips.txt")
        with open(lst, "w", encoding="utf-8") as f:
            for c in clips:
                f.write("file '%s'\n" % c.replace("'", "'\\''"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                        "-c", "copy", "-movflags", "+faststart", reel], check=True)
        print("reel", reel, "(%d points)" % len(clips))
    elif clips:
        print("one point:", clips[0])


if __name__ == "__main__":
    main()
