"""Player-specific end-to-end temporal transformer, with and without release blur."""
import numpy as np
import torch
from torch import nn
from v2_data import rows,file,ROOT,folds
from v3_metrics import metrics


class Player(nn.Module):
    def __init__(self,blur):
        super().__init__()
        self.frames = nn.Sequential(nn.Conv2d(1,12,5,3,2),nn.BatchNorm2d(12),nn.GELU(),
            nn.Conv2d(12,24,3,2,1),nn.BatchNorm2d(24),nn.GELU(),
            nn.Conv2d(24,32,3,2,1),nn.GELU(),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(128,48))
        self.pos = nn.Parameter(torch.randn(1,17,48)*.02)
        self.time = nn.TransformerEncoderLayer(48,4,96,.2,batch_first=True)
        self.head = nn.Linear(51 if blur else 48,1)
        self.blur = blur

    def forward(self,x,b):
        h = self.frames(x.flatten(0,1)[:,None]).reshape(len(x),17,48)
        h = self.time(h+self.pos).mean(1)
        return self.head(torch.cat([h,b],1) if self.blur else h).flatten()


def main():
    with np.load(ROOT/"data/v3_blur.npz") as z:
        bypath = dict(zip(z["clip"],z["pred"]))
    rs = [r for r in rows(bard=False) if r["player"]=="Derrick White" and r["path"] in bypath]
    x = []
    for r in rs:
        with np.load(file(r,"v3_native")) as z:
            assert z["t"].max()<=1e-8
            x.append(z["x"])
    x = torch.from_numpy(np.stack(x)).cuda()
    b = torch.tensor(np.stack([bypath[r["path"]] for r in rs]),device="cuda")
    y = np.array([r["make"] for r in rs])
    target = torch.tensor(y,dtype=torch.float32,device="cuda")
    games = [r["game"] for r in rs]
    print(len(rs),len(set(games)),flush=True)
    f = folds(games)
    saved = {}
    for use in (False,True):
        p = np.zeros(len(y))
        for k in range(5):
            tr,te = np.flatnonzero(f!=k),np.flatnonzero(f==k)
            norm = (b-b[tr].mean(0))/b[tr].std(0).clamp_min(.001)
            torch.manual_seed(42+k)
            m = Player(use).cuda()
            opt = torch.optim.AdamW(m.parameters(),lr=.0005)
            for _ in range(6):
                for q in torch.tensor(tr)[torch.randperm(len(tr))].split(12):
                    opt.zero_grad()
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        m(x[q].float()/127.5-1,norm[q]),target[q])
                    loss.backward()
                    opt.step()
            m.eval()
            with torch.no_grad():
                for q in torch.tensor(te).split(12):
                    p[q.numpy()] = m(x[q].float()/127.5-1,norm[q]).sigmoid().cpu().numpy()
            print(use,k,flush=True)
        print(use,metrics(y,p),flush=True)
        saved["combined" if use else "video"] = p
    np.savez(ROOT/"data/v3_player.npz",**saved,y=y,fold=f,clip=[r["path"] for r in rs])


if __name__=="__main__":
    main()
