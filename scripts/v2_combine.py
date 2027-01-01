"""One call at the release from everything: the video student, the shooter's form, the
shooter's record, the situation and, 0.1 s later, the start of the flight.

    python scripts/v2_combine.py --cut release
"""
import csv
import sys

import numpy as np

from v2_data import ROOT, folds, report, rows
from v2_probe import habits, scored

cut = sys.argv[sys.argv.index("--cut") + 1] if "--cut" in sys.argv else "release"
rs = rows()
made, games = np.array([r["make"] for r in rs]), np.array([r["game"] for r in rs])
f = folds(games)
logit = lambda p: np.log(np.clip(p, 0.01, 0.99) / (1 - np.clip(p, 0.01, 0.99)))


def column(path, values, default=np.nan):
    at = dict(zip(path, values))
    return np.array([at.get(r["path"], default) for r in rs], float)


parts = {}
for t in ("0", "1"):
    g = ROOT / f"data/v2/{cut}_t{t}.npz"
    if g.exists():
        z = np.load(g)
        parts[f"video student{', taught' if t == '1' else ''}"] = logit(column(z["clip"], z["p"].mean(0)))
        if t == "1":
            for i, k in enumerate(("long", "across", "arc", "sim")):
                parts["guessed " + k] = column(z["clip"], z["path"][:, i])
z = np.load(ROOT / "data/feats/form.npz")
at = {p: i for i, p in enumerate(z["path"])}
ok = np.array([r["path"] in at for r in rs])
form = np.full(len(rs), np.nan)
form[ok] = logit(scored(z["x"][[at[r["path"]] for r in rs if r["path"] in at]], made[ok], games[ok]))
parts["form"] = form
parts["shooter's record"] = habits(rs, made, games)
feet = np.array([r["feet"] for r in rs])
parts["distance"], parts["past 26 feet"] = feet, np.maximum(feet - 26, 0)
late, tries, hot = {}, {}, {}
for r in sorted(csv.DictReader(open(ROOT / "data/season.csv", encoding="utf8")), key=lambda r: (r["game"], int(r["path"].split("/")[1][:-4]))):
    k = r["game"], r["player"]
    late[r["path"]], tries[r["path"]] = int(r["path"].split("/")[1][:-4]), len(hot.setdefault(k, []))
    hot[k].append(int(r["make"]))
    hot[r["path"]] = np.mean(hot[k][:-1]) if len(hot[k]) > 1 else np.nan
for name, d in (("how late in the game", late), ("threes so far", tries), ("hits so far", hot)):
    parts[name] = np.array([d.get(r["path"], np.nan) for r in rs], float)
if cut == "100ms":
    first = [min((q for q in r["shot"]["rows"]), key=lambda q: abs(q["flown"] - 0.1)) if "shot" in r else None for r in rs]
    for k in ("sim", "along", "across", "angle"):
        parts["flight " + k] = np.array([q[k] if q and q["flown"] < 0.15 else np.nan for q in first], float)

x = np.stack(list(parts.values()), 1)
gone = np.isnan(x)
x = np.where(gone, np.nanmean(x, 0), x)
print(f"\neverything known at {cut}, {len(rs)} threes")
for i, name in enumerate(parts):
    q = ~gone[:, i]
    report(name, scored(None, made[q], games[q], x[q][:, [i]]), made[q], folds(games[q]))
p = scored(None, made, games, np.hstack([x, gone[:, gone.any(0)].astype(float)]))
report("ALL TOGETHER", p, made, f)
for bar in (0.55, 0.6, 0.65, 0.7, 0.75):
    sure = np.maximum(p, 1 - p) >= bar
    if sure.sum() > 20:
        print(f"  at least {100 * bar:.0f}% sure: {sure.sum()} of {len(p)} shots, right {100 * ((p >= 0.5) == made)[sure].mean():.1f}%")
