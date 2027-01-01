"""Small temporal CNN pilot. Run from repo root with python scripts/v3_dense.py."""
import json
import cv2
import numpy as np
import torch
from torch import nn
from v2_data import rows, file, folds
from v3_metrics import metrics


def indices(t, count=9):
    # Allow floating point roundoff at zero, never pad with future frames.
    return np.flatnonzero((t <= 1e-8) & (t >= -.35))[-count:]


def read(r):
    with np.load(file(r)) as z:
        ix = indices(z["t"])
        if len(ix) < 9:
            return None
        raw = z["hands"]
        edges = np.r_[0, z["size"][0].cumsum()]
        return np.stack([cv2.imdecode(raw[edges[j]:edges[j+1]], cv2.IMREAD_GRAYSCALE)
                         for j in ix])


def model():
    layers = []
    channels = 1
    for width in (8, 16, 32, 48):
        layers.extend([nn.Conv3d(channels, width, 3, (1, 2, 2), 1),
                       nn.BatchNorm3d(width), nn.SiLU()])
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(48, 1)).cuda()


def main():
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    rs = rows()
    x = np.empty((len(rs), 9, 128, 128), np.uint8)
    keep = []
    for i, r in enumerate(rs):
        a = read(r)
        if a is not None:
            x[len(keep)] = a
            keep.append(r)
        if i % 1000 == 0:
            print("decoded", i, flush=True)
    evaluate(keep, x, "dense")


def evaluate(keep, x, tag, build=model, epochs=4, lr=.001, features=False):
    def inputs(q):
        batch = torch.from_numpy(x[q]).cuda().float()
        return batch if features else batch[:, None]/127.5-1

    torch.manual_seed(42)
    games = np.array([r["game"] for r in keep])
    y = np.array([r["make"] for r in keep], dtype=np.float32)
    f = folds(games)
    pred = np.zeros(len(y))
    balanced = np.zeros(len(y))
    rng = np.random.default_rng(42)
    for k in range(5):
        train, test = np.flatnonzero(f != k), np.flatnonzero(f == k)
        assert not set(games[train]).intersection(games[test])
        net = build()
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        prior = y[train].mean()
        weight = torch.tensor((1-prior)/prior, device="cuda", dtype=torch.float32)
        loss = nn.BCEWithLogitsLoss(pos_weight=weight)
        for epoch in range(epochs):
            rng.shuffle(train)
            for i in range(0, len(train), 12):
                q = train[i:i+12]
                batch = inputs(q)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda"):
                    err = loss(net(batch).flatten(), torch.from_numpy(y[q]).cuda())
                err.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            for i in range(0, len(test), 12):
                q = test[i:i+12]
                batch = inputs(q)
                pred[q] = net(batch).flatten().cpu().numpy()
        print("finished fold", k, flush=True)
        # Undo training class weighting for the natural-prior estimate.
        balanced[test] = pred[test]
        pred[test] -= np.log(weight.item())
    print(tag, "peak MiB", torch.cuda.max_memory_allocated()/2**20)
    for name, logits in (("balanced", balanced), ("natural", pred)):
        print(name, json.dumps(metrics(y, torch.tensor(logits).sigmoid().numpy()), indent=2))
    np.savez(f"data/v3_{tag}.npz", clip=[r["path"] for r in keep], fold=f,
             made=y, balanced_logits=balanced, adjusted_logits=pred)


if __name__ == "__main__":
    main()



