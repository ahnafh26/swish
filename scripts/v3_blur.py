"""Synthetic single-exposure blur. Recover streak length and axis, not absolute speed."""
import cv2
import numpy as np
import torch
from torch import nn
from v2_data import rows,file,ROOT


def render(rng,n):
    y,x = np.mgrid[:40,:40].astype("f")-19.5
    images,labels = [],[]
    for _ in range(n):
        length = rng.uniform(0,14)
        angle = rng.uniform(0,np.pi)
        dx,dy = length*np.cos(angle),length*np.sin(angle)
        cx,cy = rng.normal(0,2,2)
        radius = rng.uniform(6,14)
        bg = cv2.resize(rng.uniform(20,235,(6,6)).astype("f"),(40,40))
        dark = rng.uniform(40,130)
        im = np.zeros_like(x)
        for u in np.linspace(-.5,.5,9):
            a,b = x-cx-u*dx,y-cy-u*dy
            mask = np.clip(radius+.5-np.hypot(a,b),0,1)
            ball = dark+1.5*b-25*(abs(a+.3*b)<.75)
            im += (bg*(1-mask)+ball*mask)/9
        im = cv2.GaussianBlur(im,(7,7),rng.uniform(.35,1.6))
        jpg = cv2.imencode(".jpg",im.clip(0,255).astype("uint8"),[1,int(rng.integers(35,94))])[1]
        images.append(cv2.imdecode(jpg,0))
        labels.append([length,length*np.cos(2*angle),length*np.sin(2*angle)])
    return np.stack(images),np.array(labels,dtype="f")


def train():
    x,y = render(np.random.default_rng(720),9000)
    torch.manual_seed(42)
    net = nn.Sequential(nn.Conv2d(1,16,5,2,2),nn.ReLU(),nn.Conv2d(16,32,3,2,1),
                        nn.ReLU(),nn.Conv2d(32,48,3,2,1),nn.ReLU(),nn.Flatten(),
                        nn.Linear(1200,64),nn.ReLU(),nn.Linear(64,3)).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    x = torch.from_numpy(x).cuda().float()[:,None]/127.5-1
    target = torch.from_numpy(y).cuda()
    for _ in range(15):
        for q in torch.randperm(8000).split(128):
            opt.zero_grad()
            loss = (net(x[q])-target[q]).square().mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = net(x[8000:]).cpu().numpy()
    print("synthetic length MAE, correlation",np.abs(pred[:,0]-y[8000:,0]).mean(),
          np.corrcoef(pred[:,0],y[8000:,0])[0,1],flush=True)
    return net.eval()


if __name__=="__main__":
    cv2.setNumThreads(1)
    net = train()
    rs = [r for r in rows(bard=False) if file(r,"v3_native").exists()]
    x = []
    for r in rs:
        with np.load(file(r,"v3_native")) as z:
            assert z["t"][-1]<=1e-8
            x.append(z["x"][-1,60:100,60:100])
    with torch.no_grad():
        a = torch.from_numpy(np.stack(x)).cuda().float()[:,None]/127.5-1
        pred = torch.cat([net(q) for q in a.split(128)]).cpu().numpy()
    np.savez(ROOT/"data/v3_blur.npz",clip=[r["path"] for r in rs],pred=pred)
