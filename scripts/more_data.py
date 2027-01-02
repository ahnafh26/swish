"""Would more clips help? Teach the flight model with a share of the games, and with the
season's threes and the twos on top. Scored on threes from games left out."""
import glob
import pickle

import numpy as np
import torch

from train_call import DEV, ROOT, Nets, auc, fit, run, table, usable

if __name__ == "__main__":
    torch.manual_seed(0)
    load = lambda k: pickle.load(open(ROOT / f"data/shots_{k}.pkl", "rb"))
    film = [r for f in sorted(glob.glob(str(ROOT / "data/tracked/part*.pkl"))) for r in pickle.load(open(f, "rb"))]
    real = [r for k in ("train", "more") for r in load(k) if usable(r)]
    extra = {"season": [r for r in load("season") if usable(r)], "twos": [r for r in load("twos") if usable(r)]}
    X, i, left, w = table(real)
    y, g = np.array([r["make"] for r in real], float), np.array([r["game"] for r in real])
    mean, sd = X.mean(0), X.std(0) + 1e-6
    scale = lambda X: np.clip((X - mean) / sd, -5, 5).astype("f4")
    Z = scale(X)
    Xf, jf, _, wf = table(film)
    base = fit(Nets(X.shape[1]).to(DEV), scale(Xf), np.array([r["make"] for r in film], float)[jf], wf, 4000, 3e-3, 1e-2)
    state = {k: v.clone() for k, v in base.state_dict().items()}
    add = {}
    for k, v in extra.items():
        a, b, _, c = table(v)
        add[k] = scale(a), np.array([r["make"] for r in v], float)[b], c
    last = np.array([np.where(i == n)[0][np.argmax(left[i == n] <= 0.3)] for n in range(len(y))])
    games = np.random.default_rng(0).permutation(np.unique(g))

    def score(name, share=1.0, more=(), steps=400, anchor=0.02):
        p = np.zeros((2, len(y)))
        for s in range(2):
            for k in range(8):
                te = np.isin(g, games[k::8])
                rest = [q for q in games if q not in set(games[k::8])]
                keep = np.random.default_rng(s).permutation(rest)[:round(share * len(rest))]
                tr = np.isin(g[i], keep)
                A = [(Z[tr], y[i][tr], w[tr])] + [add[m] for m in more]
                n = Nets(X.shape[1]).to(DEV)
                n.load_state_dict(state)
                if share:
                    fit(n, *(np.concatenate(q) for q in zip(*A)), steps, 1e-3, 0.0, anchor=anchor)
                p[s, te] = run(n, Z[last[te]])
        q = p.mean(0)
        ll = -np.mean(np.log(np.clip(np.where(y == 1, q, 1 - q), 1e-3, 1)))
        print(f"{name:<32} log loss {ll:.4f}  auc {auc(q, y):.3f}  right {np.mean((q >= 0.5) == (y == 1)):.1%}", flush=True)

    print(len(real), "threes,", {k: len(v) for k, v in extra.items()})
    score("tracked threes only", 0)
    for s in (0.25, 0.5, 1.0):
        score(f"{s:.0%} of the games", s)
    score("and the season's threes", 1, ("season",))
    score("and the twos", 1, ("twos",))
    score("and both", 1, ("season", "twos"))
    score("both, held on loosely", 1, ("season", "twos"), 1200, 0.004)
