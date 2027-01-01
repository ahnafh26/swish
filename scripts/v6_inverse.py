"""Differentiable inverse rendering of moving ball masks and a rotating seam proxy."""
import numpy as np
import torch
from v5_recover import Recover,render,synthetic,OUT
from v3_metrics import metrics
from v2_data import folds
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


def refine(x,initial,seam=True,steps=35):
    n = len(x)
    device = x.device
    y,u = torch.meshgrid(*[torch.arange(64,device=device)-32]*2,indexing="ij")
    t = torch.arange(-4,1,device=device)[None,:,None,None]
    # Median background and a robust loss reduce the impact of moving clutter.
    bg = x.median(1,keepdim=True).values
    delta = torch.zeros((n,10),device=device,requires_grad=True)
    opt = torch.optim.Adam([delta],lr=.09)
    for _ in range(steps):
        a = delta[:,:,None,None,None]
        vx,vy,cx,cy,r = initial[:,:,None,None,None].unbind(1)
        vx,vy = vx+a[:,0],vy+a[:,1]
        age = t+t*t*(.04+.03*a[:,5].tanh())
        dx = u-cx-a[:,2]-vx*age
        dy = y-cy-a[:,3]-vy*age
        color = .30+.18*a[:,6].tanh()
        theta = a[:,7]+t*.5*a[:,8].tanh()
        exposure = a[:,9].sigmoid()
        image = 0
        for s in (-.5,0,.5):
            i,j = dx-s*vx*exposure,dy-s*vy*exposure
            mask = torch.sigmoid((r+a[:,4]-torch.sqrt(i*i+j*j+1e-5))*1.5)
            stripe = torch.exp(-.6*(i*theta.cos()+j*theta.sin()).square()) if seam else 0
            image = image+(bg+mask*(color+.006*j-.12*stripe-bg))/3
        loss = ((image-x).square()+.001).sqrt().mean((1,2,3))
        opt.zero_grad()
        (loss+.00012*delta[:,:5].square().mean(1)).sum().backward()
        opt.step()
    return torch.cat([initial+delta[:,:5],.5*delta[:,8:9].tanh(),loss[:,None]],1).detach()


def main():
    torch.manual_seed(65)
    m = Recover().cuda()
    m.load_state_dict(torch.load(OUT/"recover.pt",weights_only=True))
    m.eval()
    # Separate synthetic seed from V5 training.
    a = synthetic(512,65)
    x,_ = render(a)
    target = torch.cat([a[2],a[3],a[1][:,None]],1)
    with torch.no_grad():
        init = m(x)[0]*torch.tensor([10,10,3,3,12],device="cuda")
    for mode in ("initial","disk","seam"):
        q = init if mode=="initial" else torch.cat([refine(b,c,mode=="seam") for b,c in zip(x.split(64),init.split(64))])
        print(mode,abs(q[:,:5]-target).mean(0),flush=True)
    with np.load(OUT/"quality.npz") as data,np.load(OUT/"recovered.npz") as z:
        assert np.array_equal(data["clip"],z["clip"])
        x = torch.from_numpy(data["x"]).cuda().float()/255
        init = torch.from_numpy(z["x"][:,:5]).cuda()
        paths = data["clip"]
    q = torch.cat([refine(b,c) for b,c in zip(x.split(64),init.split(64))]).cpu().numpy()
    with np.load(OUT/"oof.npz") as z:
        assert np.array_equal(paths,z["clip"])
        y,f = z["y"],z["fold"]
    for name,h in (("original",init.cpu().numpy()),("rendered",q)):
        p = np.zeros(len(y))
        for k in range(5):
            model = HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=5,l2_regularization=10,
                                                    early_stopping=False,random_state=65)
            p[f==k] = model.fit(h[f!=k],y[f!=k]).predict_proba(h[f==k])[:,1]
        print(name,metrics(y,p),flush=True)
    np.savez(OUT.parent/"v6_inverse.npz",clip=paths,x=q,p=p,y=y,fold=f)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
