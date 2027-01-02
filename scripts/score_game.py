"""Score a complete replay using independent annotations in video seconds."""
import argparse
import csv
import json
import math
from collections import Counter
from statistics import median


def match(truth, shots, tolerance=.25):
    """Maximize chronological matches, then minimize absolute release error."""
    n, m = len(truth), len(shots)
    dp = [[(0, 0.)] * (m + 1) for _ in range(n + 1)]
    for i, a in enumerate(truth, 1):
        for j, b in enumerate(shots, 1):
            gap = abs(a - b)
            best = max(dp[i-1][j], dp[i][j-1])
            if gap <= tolerance:
                k, neg = dp[i-1][j-1]
                best = max(best, (k+1, neg-gap))
            dp[i][j] = best
    pairs = {}
    while n and m:
        if dp[n][m] == dp[n][m-1]:
            m -= 1
        elif dp[n][m] == dp[n-1][m]:
            n -= 1
        else:
            n -= 1
            m -= 1
            pairs[n] = m
    return pairs


def score(labels, log, start=0., duration=None):
    origin = log.get("video_origin")
    if origin is None or not math.isfinite(origin):
        raise ValueError("Need replay timing from a new live.py --video log")
    if not math.isfinite(start) or start < 0 or (duration is not None and
            (not math.isfinite(duration) or duration <= 0)):
        raise ValueError("invalid annotated interval")
    origin += start
    labels = sorted(labels, key=lambda x: float(x["release"]))
    if len({x["id"] for x in labels}) != len(labels):
        raise ValueError("duplicate annotation id")
    shots = sorted((s for s in log["shots"] if s["release"] >= origin and
                    (duration is None or s["release"] < origin+duration)),
                   key=lambda x: x["release"])
    releases = [float(x["release"]) for x in labels]
    pairs = match(releases, [x["release"]-origin for x in shots])
    used = set(pairs.values())
    stats = Counter(attempts=0, tracks=0, first=0, first_right=0, locks=0, right=0, late=0)
    leads = []
    details = []
    for i, a in enumerate(labels):
        release, rim = releases[i], float(a["rim"])
        if not (0 <= release < rim < math.inf) or a["result"] not in ("IN", "OUT"):
            raise ValueError(f"invalid annotation {a}")
        if duration is not None and rim > duration:
            raise ValueError("annotation outside scoring window")
        if a["eligible"] not in ("0", "1"):
            raise ValueError("eligible must be 0 or 1")
        s = shots[pairs[i]] if i in pairs else {}
        if a["eligible"] == "0":
            stats["excluded_locks"] += int(bool(s.get("lock")))
            continue
        stats["attempts"] += 1
        stats["tracks"] += int(bool(s))
        detail = dict(id=a["id"], kind=a["kind"], status="unmatched" if not s else "no_lock")
        if s.get("late") and not s.get("lock"):
            stats["suppressed_late"] += 1
            detail["status"] = "suppressed_late"
        for key in ("first", "lock"):
            c, reported = s.get(key), s.get(key+"_reported")
            if not c:
                continue
            if reported is None:
                stats["unreported_"+key] += 1
                continue
            lead = rim - (reported-origin)
            detail[key+"_lead"] = round(lead, 4)
            if lead <= 0:
                if key == "lock":
                    stats["late"] += 1
                    detail["status"] = "late"
                continue
            right = c["call"] == a["result"]
            if key == "first":
                stats["first"] += 1
                stats["first_right"] += int(right)
            else:
                stats["locks"] += 1
                stats["right"] += int(right)
                detail["status"] = "right" if right else "wrong"
                leads.append(lead)
        details.append(detail)
    extras = [dict(release=round(x["release"]-origin, 4), call=x["lock"]["call"],
                   reported=x.get("lock_reported") is not None)
              for i, x in enumerate(shots) if i not in used and x.get("lock")]
    stats["unmatched_locks"] = len(extras)
    return dict(counts=dict(stats), median_lead=median(leads) if leads else None, attempts=details, unmatched=extras)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels")
    parser.add_argument("log")
    parser.add_argument("--start", type=float, default=0., help="video time corresponding to label time zero")
    parser.add_argument("--duration", type=float, help="annotated seconds")
    args = parser.parse_args()
    with open(args.labels, encoding="utf-8-sig") as f, open(args.log, encoding="utf8") as g:
        print(json.dumps(score(list(csv.DictReader(f)), json.load(g), args.start, args.duration), indent=2))
