"""Call the shots of a game that is on your screen right now.

    python live.py                      # drag a box around the game, press Enter
    python live.py --window "Chrome"    # or watch one window
    python live.py --video game.mp4     # or play a file at normal speed

Keep the swish window off the game itself. Press q to quit.
"""
import argparse
import json
import time

import cv2
import numpy as np

from swish import overlay
from swish.engine import CLOSE, THREE
from swish.live import Live, playing, screen
from swish.vision import BALL, HOOP, ahead, frames


def pick(monitor):
    """Let the user drag a box around the picture."""
    img = next(iter(s := screen(monitor)))[1]
    s.close()
    k = min(1.0, 1400 / img.shape[1])
    name = "Drag a box around the game, then press Enter"
    x, y, w, h = (int(v / k) for v in cv2.selectROI(name, cv2.resize(img, None, fx=k, fy=k), False, False))
    cv2.destroyWindow(name)
    if w < 300 or h < 170:
        raise SystemExit("that box is too small, the game should fill it")
    return x, y, w, h


def zone(dist):
    # Range bands only. The broadcast does not reliably show the shooter's toes.
    return "three-range" if dist >= THREE else "mid-range" if dist >= CLOSE else "at the rim"


def tally(shots, all_ranges=False):
    eligible = [s for s in shots if all_ranges or s.dist >= THREE]
    locked = [s for s in eligible if "lock" in s.calls]
    known = [s for s in locked if s.seen_made is not None]
    return dict(first=sum("release" in s.calls for s in eligible), lost=sum(bool(s.lost) for s in eligible),
                tracked=len(eligible), calls=len(locked), read=len(known),
                matched=sum(int((s.calls["lock"]["call"] == "IN") == s.seen_made) for s in known))


def range_report(shots):
    """Keep near-basket attempts separate without dropping uncertain tracks."""
    return {band: tally([s for s in shots if zone(s.dist) == band], True)
            for band in ("at the rim", "mid-range", "three-range")}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    a.add_argument("--window", help="part of the window title")
    a.add_argument("--monitor", type=int, default=1)
    a.add_argument("--area", help="x,y,w,h on the screen, instead of dragging")
    a.add_argument("--video", help="play this file instead of watching the screen")
    a.add_argument("--sure", default="80", choices=["70", "80", "90"], help="how sure to be before locking the call early")
    a.add_argument("--twos", action="store_true", help="include experimental shorter shots (default)")
    a.add_argument("--v7", action="store_true", help="selective three-point calls only")
    a.add_argument("--at-release", action="store_true", help="lock the first read and keep it. Right no more often than always saying OUT")
    a.add_argument("--seconds", type=float, help="stop after this long")
    a.add_argument("--hide", action="store_true", help="no window, only print")
    a.add_argument("--log", help="write every shot to this json file at the end")
    a = a.parse_args()
    if a.v7 and (a.twos or a.at_release or a.sure != "80"):
        raise SystemExit("--v7 uses its own three-point lock policy, omit --twos, --at-release and --sure")
    a.twos = not a.v7
    cv2.setNumThreads(4)
    origin = []
    published = {}
    if a.video:
        live = Live(playing(ahead(frames(a.video)), origin), a.sure, clock=False, at_release=a.at_release, twos=a.twos, selective=a.v7)
    else:
        area = tuple(map(int, a.area.split(","))) if a.area else None if a.window else pick(a.monitor)
        live = Live(screen(a.monitor, a.window, area), a.sure, at_release=a.at_release, twos=a.twos, selective=a.v7)
    print("watching, q in the window to quit")
    if not a.hide:
        cv2.namedWindow("swish", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("swish", 960, 540)
        if not a.video:
            import ctypes
            u = ctypes.windll.user32
            if u.GetSystemMetrics(76) + u.GetSystemMetrics(78) >= u.GetSystemMetrics(0) + 1000:
                cv2.moveWindow("swish", u.GetSystemMetrics(0) + 25, 60)
    missed = []
    shown, hint, told, t0, black = None, None, set(), time.time(), False
    next_status = t0 + 30
    while not live.stop.is_set() and not (a.seconds and time.time() - t0 > a.seconds):
        o = live.latest()
        if time.time() >= next_status:
            next_status = time.time() + 30
            source_ms = 1000 * np.median(live.input_lag[-120:] or [0])
            total_ms = 1000 * np.median(live.lag[-120:] or [0])
            print(f"{live.count['done']} processed, input lag {source_ms:.0f} ms, total lag {total_ms:.0f} ms", flush=True)
            if a.video and source_ms > 250:
                print("Replay input behind schedule. Try a 720p H.264 copy before scoring timing.")
        if live.dark > 60 and not black:
            black = True
            print("the picture is black: this player does not allow its picture to be read")
        if o is None:
            if not a.hide and cv2.waitKey(1) == ord("q"):
                break
            continue
        s, now = o["shot"], time.strftime("%H:%M:%S")
        if o["hint"] and o["hint"] is not hint:
            hint = o["hint"]
            if not a.v7:
                print(f"{now}  possible release")
        if s:
            shown = (s, o["t"])
            for k, word in (("release", "first read"), ("lock", "LOCKED")):
                if (not a.v7 or k == "lock") and k in s.calls and (id(s), k) not in told:
                    told.add((id(s), k))
                    published[id(s), k] = time.perf_counter()
                    c = s.calls[k]
                    print(f"{now}  {s.dist / 0.3048:.0f} ft  {word} {c['call']}, {100 * c['p']:.0f}% to go in, "
                          f"{c['after']:.2f}s after release, {c.get('net_lead', c['left']):.2f}s before the rim")
        if not a.hide:
            img = o["img"].copy()
            overlay.draw(img, o["frame"], s, None, o["pose"], o["view"],
                         shown[0] if shown and o["t"] - shown[1] < 2.0 else None)
            if not a.v7:
                stats = tally(live.eng.shots, True)
                ball = len(o["frame"].of(BALL)) > 0
                rim = len(o["frame"].of(HOOP, 0.3)) > 0
                line = (f"WATCHING {live.count['done']}   Ball {'yes' if ball else '-'}   Rim {'yes' if rim else '-'}"
                        f"   Detected {stats['tracked']}   First {stats['first']}   Locked {stats['calls']}"
                        f"   Lost {stats['lost']}   M: missed {len(missed)}")
                cv2.rectangle(img, (15, 10), (1255, 49), overlay.DARK, -1)
                overlay.text(img, line, (25, 37), .57)
                bands = range_report(live.eng.shots)
                detail = "   ".join(f"{name.upper()} {b['calls']}/{b['tracked']}"
                                    for name, b in bands.items())
                overlay.text(img, "Locked / detected    " + detail, (25, 76), .53)
            else:
                stats = tally(live.eng.shots)
                line = f"WATCHING {live.count['done']}   " + "{calls}/{tracked} called    Auto agreement {matched}/{read}".format(**stats)
                cv2.rectangle(img, (15, 10), (810, 49), overlay.DARK, -1)
                overlay.text(img, line, (25, 37), .59)
            cv2.imshow("swish", img)
            key = cv2.waitKey(1)
            if key == ord("m"):
                missed.append(round(o["t"], 3))
            if key == ord("q"):
                break
    live.stop.set()
    if live.error:
        raise live.error
    n, lag = live.count, np.array(live.lag or [0])
    print(f"{n['done']} pictures in {time.time() - t0:.0f}s, {n['skipped']} skipped, "
          f"{1000 * np.median(lag):.0f} ms behind (worst 1%: {1000 * np.quantile(lag, 0.99):.0f} ms)")
    went = {None: "?", True: "IN", False: "OUT"}
    for s in live.eng.shots:
        c = s.calls.get("lock")
        print(f"  {s.dist / 0.3048:3.0f} ft  {c['call'] if c else 'no call':<8} went", went[s.seen_made])
    known = [(s.calls["lock"]["call"] == "IN") == s.seen_made for s in live.eng.shots
             if "lock" in s.calls and s.seen_made is not None]
    if known:
        print(f"locked call right on {sum(known)} of {len(known)} shots whose result could be read")
    if a.log:
        associated = {id(s.hint) for s in live.eng.shots if s.hint is not None}
        candidates = [round(h["t"], 3) for h in live.eng.hints if id(h) not in associated]
        r = lambda c: c and {k: round(float(v), 3) if isinstance(v, float) else v for k, v in c.items()}
        rows = [dict(release=round(s.release, 6),
                     first_reported=published.get((id(s), "release")),
                     lock_reported=published.get((id(s), "lock")), feet=round(s.dist / 0.3048, 1), alert=s.hint and round(s.hint["t"], 2),
                     seen=round(s.seen, 2), first=r(s.calls.get("release")), lock=r(s.calls.get("lock")),
                     zone=zone(s.dist), late=s.late, passed=s.passed, lost=s.lost, went=went[s.seen_made]) for s in live.eng.shots]
        with open(a.log, "w") as f:
            json.dump(dict(input_lag_median=float(np.median(live.input_lag)) if live.input_lag else None,
                           input_lag_p95=float(np.quantile(live.input_lag, .95)) if live.input_lag else None,
                           total_lag_p95=float(np.quantile(lag, .95)),
                           video_origin=origin[0] if origin else None, pictures=n, source="replay" if a.video else "screen",
                           v7=a.v7, unconfirmed_release_times=candidates, marked_misses=missed, all_ranges=tally(live.eng.shots, True),
                           by_range=range_report(live.eng.shots), three_range=tally(live.eng.shots), behind=float(np.median(lag)), worst=float(np.quantile(lag, 0.99)), shots=rows), f, indent=1)


if __name__ == "__main__":
    main()
