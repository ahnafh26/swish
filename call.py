"""Call the shots in a video.

    python call.py clips/famous/kawhi_2019_all_angles.mp4 --end 10
    python call.py game.mp4 --start 12:30 --end 15:00

Writes out/<name>.mp4 with the calls drawn on, and out/<name>.json.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2

from swish import overlay
from swish.engine import Engine
from swish.vision import H, W, Eyes, ahead, frames

ROOT = Path(__file__).resolve().parent


def seconds(s):
    out = 0.0
    for part in str(s).split(":"):
        out = out * 60 + float(part)
    return out


def summary(s):
    r = lambda c: c and {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()}
    return dict(release=round(s.release, 3), alert=s.hint and round(s.hint["t"], 3), feet=round(s.dist / 0.3048, 1), hoop=s.side,
                at_release=r(s.calls.get("release")), locked=r(s.calls.get("lock")),
                final_p=round(s.log[-1]["p"], 3), looked_made=s.seen_made)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    a.add_argument("video")
    a.add_argument("--start", default="0")
    a.add_argument("--end")
    a.add_argument("--out")
    a.add_argument("--sure", default="80", choices=["70", "80", "90"], help="how sure to be before locking the call early")
    a.add_argument("--twos", action="store_true", help="call two-pointers too. Not trained for them, and not good at them")
    a.add_argument("--at-release", action="store_true", help="lock the first read and keep it. Right no more often than always saying OUT")
    a.add_argument("--cpu", action="store_true", help="run without an NVIDIA GPU (slow)")
    a = a.parse_args()
    src = Path(a.video)
    start, end = seconds(a.start), seconds(a.end) if a.end else None
    out = Path(a.out) if a.out else ROOT / "out" / f"{src.stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = cv2.VideoCapture(str(src)).get(cv2.CAP_PROP_FPS) or 30.0

    eyes, eng = Eyes(device="cpu" if a.cpu else 0, joints=True), Engine.load(a.sure, a.twos, a.at_release)
    raw = out.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    held = held_t = shown = hint = None
    t0, n, told = time.time(), 0, set()
    for t, img in ahead(frames(src, start, end)):
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        f = eyes.look(img, t)
        s = eng.feed(f)
        if held is not None:
            for _ in range(max(1, round((t - held_t) * fps))):
                vw.write(held)
        if eng.hint and eng.hint is not hint:
            hint = eng.hint
            print(f"{t:7.2f}s  shot, {100 * hint['p']:.0f}% usual from there")
        if s:
            shown = (s, t)
            for k, c in s.calls.items():
                if (id(s), k) not in told:
                    told.add((id(s), k))
                    print(f"{t:7.2f}s  {s.dist/0.3048:.0f} ft  {'first read' if k == 'release' else 'LOCKED':<11}{c['call']:<4}"
                          f"p={c['p']:.2f}  {c['after']:.2f}s after release, {c['left']:.2f}s to the rim")
        img = img.copy()
        overlay.draw(img, f, s, eng.hint, eng.pose_now() if s else None, eng.view,
                     shown[0] if shown and t - shown[1] < 2.0 else None)
        held, held_t, n = img, t, n + 1
    if held is None:
        raise SystemExit("no frames in that range")
    vw.write(held)
    vw.release()
    clip = ["-ss", str(start)] + (["-t", str(end - start)] if end else [])
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), *clip, "-i", str(src),
                        "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "20", "-pix_fmt",
                        "yuv420p", "-c:a", "aac", "-shortest", str(out)])
    if r.returncode == 0:
        raw.unlink()
    out.with_suffix(".json").write_text(json.dumps([summary(s) for s in eng.shots], indent=1))
    print(f"{len(eng.shots)} shots, {n / (time.time() - t0):.1f} frames/s -> {out}")


if __name__ == "__main__":
    main()
