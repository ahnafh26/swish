"""Jointly fine-tune synthetic track encoder and motion projection on NBA training games."""
import copy
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v3_sim_transfer import generate, noise_bank, real, features, design, T
from v2_data import ROOT, folds
from v3_metrics import metrics


def motion(rs):
    blocks = []
    for view in ("hands","body","wide"):
        with np.load(ROOT/f"data/feats/mvit_{view}_release.npz") as z:
            idx = {p:i for i,p in enumerate(z["path"])}
            blocks.append(z["x"][[idx[r["path"]] for r in rs]])
    return np.column_stack(blocks)


def tensor(a):
    return torch.as_tensor(a,dtype=torch.float32)


def optimize(net,x,y,epochs,lr,loss):
    opt = torch.optim.AdamW(net.parameters(),lr=lr)
    net.train()
    for _ in range(epochs):
        for j in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            loss(net(x[j]),y[j]).backward()
            opt.step()


class Joint(nn.Module):
    def __init__(self,encoder,n,m):
        super().__init__()
        self.n = n
        self.encoder = copy.deepcopy(encoder)
        self.video = nn.Sequential(nn.Dropout(.4),nn.Linear(m,32),nn.ReLU()) if m else None
        self.head = nn.Linear(32 if not m or encoder is None else 64,1)

    def forward(self,x):
        h = []
        if self.encoder is not None:
            h.append(self.encoder(x[:,:self.n]))
        if self.video is not None:
            h.append(self.video(x[:,self.n:]))
        return self.head(torch.cat(h,1)).flatten()


def main():
    torch.manual_seed(17)
    ref,C,pose,uv,a,v,y = generate(np.random.default_rng(17),24000,T,noise_bank(17),jitter=True)
    sim = features(ref,C,pose,uv,np.zeros(len(y)))
    goals = tensor(StandardScaler().fit_transform(np.column_stack([v,a[:,3:],y])))
    x,truth,rs = real()
    video = motion(rs)
    games = np.array([r["game"] for r in rs])
    f = folds(games)
    saved = {}
    for k in (1,4,7,13):
        raw = design(sim,k)
        scaler = StandardScaler().fit(raw)
        train = tensor(scaler.transform(raw))
        track = tensor(scaler.transform(design(x,k)).clip(-5,5))
        n = track.shape[1]
        encoder = nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
        optimize(nn.Sequential(encoder,nn.Linear(32,7)),train,goals,14,.002,nn.MSELoss())
        for mode in (["motion"] if k==1 else [])+["physics","joint","scratch"]:
            p = np.zeros(len(rs))
            for j in range(5):
                tr,te = np.flatnonzero(f!=j),np.flatnonzero(f==j)
                assert not set(games[tr]).intersection(games[te])
                z = tensor(StandardScaler().fit(video[tr]).transform(video).clip(-5,5))
                inputs = torch.cat([track,z],1)
                votes = []
                for seed in range(3):
                    torch.manual_seed(100*j+seed)
                    net = Joint(None if mode=="motion" else encoder,n,0 if mode=="physics" else z.shape[1])
                    if mode=="scratch":
                        for layer in net.encoder:
                            if isinstance(layer,nn.Linear):
                                layer.reset_parameters()
                    optimize(net,inputs[tr],tensor(truth[tr]),5,.0004,nn.BCEWithLogitsLoss())
                    with torch.no_grad():
                        votes.append(net.eval()(inputs[te]).sigmoid().numpy())
                p[te] = np.mean(votes,0)
            saved[f"{mode}_{k}"] = p
            print(k,mode,metrics(truth,p),flush=True)
    np.savez(ROOT/"data/v3_joint.npz",**saved,y=truth,game=games,fold=f,clip=[r["path"] for r in rs])


if __name__=="__main__":
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        main()
