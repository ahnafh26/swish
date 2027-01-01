"""Project known 3D launches into short noisy exposures and reconstruct the ball."""
import numpy as np
import torch
from torch import nn
from v5_quality import OUT
from v3_launch import launch,ph
from swish import camera


def synthetic(n,seed):
    rng = np.random.default_rng(seed)
    params = np.column_stack([rng.uniform(6.5,9.5,n),rng.normal(2.65,.14,n),
        rng.uniform(-1.55,1.55,n),rng.normal(49,4,n),rng.normal(0,.23,n),rng.normal(0,.11,n)])
    p,v = launch(params)
    C = rng.uniform([9,20,6],[15,37,14],(n,3))
    C[:,1] *= rng.choice([-1,1],n)
    d = p-C
    distance = np.linalg.norm(d,axis=1)
    rot = camera.rot(np.arctan2(d[:,0],d[:,1]),np.arctan2(-d[:,2],np.linalg.norm(d[:,:2],axis=1)))
    vel = np.einsum("nij,nj->ni",rot,v)
    radius = rng.uniform(8,17,n)
    # Approximate hand-driven approach with a random acceleration ramp.
    t = np.arange(-4,1)/60
    elapsed = t+rng.uniform(1,4,(n,1))*t**2
    scale = radius[:,None]/ph.BALL_R/(1+elapsed*vel[:,2:]/distance[:,None])
    center = rng.normal(0,2,(n,2))
    xy = center[:,None]+vel[:,None,:2]*(elapsed*scale)[:,:,None]
    speed = vel[:,:2]*radius[:,None]/ph.BALL_R/60
    return [torch.tensor(a,dtype=torch.float32,device="cuda") for a in
            (xy,radius,speed,center,ph.simulate(p,v)["made"].astype(float))]


def render(args):
    xy,r,v,c,_ = args
    n = len(xy)
    rand = lambda *s: torch.rand(n,*s,device="cuda")
    y,x = torch.meshgrid(*[torch.arange(64,device="cuda")-32]*2,indexing="ij")
    bg = nn.functional.interpolate(rand(1,8,8),size=64,mode="bilinear")*.8+.1
    color = rand(1,1,1)*.36+.12
    exposure = rand(1,1,1)*.65+.15
    spin = rand(1,1,1)*3.14+torch.arange(5,device="cuda")[None,:,None,None]*rand(1,1,1)*.38
    im = 0
    for u in (-.5,0,.5):
        dx = x-xy[:,:,0,None,None]-u*exposure*v[:,0,None,None,None]
        dy = y-xy[:,:,1,None,None]-u*exposure*v[:,1,None,None,None]
        disk = (r[:,None,None,None]+.5-torch.sqrt(dx**2+dy**2)).clamp(0,1)
        seam = (abs(dx*spin.cos()+dy*spin.sin())<.8).float()
        im = im+(bg*(1-disk)+disk*(color+dy*.006-.12*seam))/3
    im = nn.functional.avg_pool2d(im,3,1,1)+torch.randn_like(im)*.035
    target = ((x-c[:,0,None,None])**2+(y-c[:,1,None,None])**2<r[:,None,None]**2).float()
    return im.clamp(0,1),target


class Recover(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(5,16,5,2,2),nn.ReLU(),nn.Conv2d(16,32,3,2,1),
                                 nn.ReLU(),nn.Conv2d(32,48,3,2,1),nn.ReLU())
        self.mask = nn.Conv2d(48,1,1)
        self.head = nn.Sequential(nn.Flatten(),nn.Linear(3072,64),nn.ReLU(),nn.Linear(64,5))

    def forward(self,x):
        z = self.enc(x)
        return self.head(z),self.mask(z)[:,0]


def main():
    torch.manual_seed(17)
    m = Recover().cuda()
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    a = synthetic(13000,17)
    scale = torch.tensor([10,10,3,3,12],device="cuda")
    labels = torch.cat([a[2],a[3],a[1][:,None]],1)
    for epoch in range(7):
        for i in torch.randperm(12000,device="cuda").split(96):
            x,mask = render([q[i] for q in a])
            p,z = m(x)
            loss = ((p-labels[i]/scale)**2).mean()+nn.functional.binary_cross_entropy_with_logits(z,nn.functional.avg_pool2d(mask,8))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(epoch,float(loss.detach()),flush=True)
    with torch.no_grad():
        x,mask = render([q[12000:] for q in a])
        p,z = m(x)
        print("MAE vx vy cx cy radius",abs(p*scale-labels[12000:]).mean(0))
        print("constant MAE",abs(labels[:12000].median(0).values-labels[12000:]).mean(0))
        with np.load(OUT/"quality.npz") as data:
            x = torch.from_numpy(data["x"]).cuda().float()/255
            clip = data["clip"]
        out = []
        for q in x.split(96):
            p,z = m(q)
            out.append(torch.cat([p*scale,z.sigmoid().flatten(1)],1).cpu().numpy())
        np.savez(OUT/"recovered.npz",x=np.vstack(out),clip=clip)
        torch.save(m.state_dict(),OUT/"recover.pt")


if __name__=="__main__":
    main()
