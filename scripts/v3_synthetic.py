"""Synthetic ball observations and exact physical labels. No outcome inputs."""
import cv2
import numpy as np
from v3_launch import launch, ph
from swish import camera


def noise_bank(seed, n=2000):
    """Centroid errors from shutter blur, texture, JPEG compression and pixel phase."""
    rng = np.random.default_rng(seed)
    y,x = np.mgrid[:48,:48]
    errors = []
    for _ in range(n):
        cx,cy = rng.uniform(23,25,2)
        dx,dy = rng.uniform(-9,9,2)
        r = rng.uniform(6,14)
        alpha = np.mean([np.clip(r+.5-np.hypot(x-cx-u*dx,y-cy-u*dy),0,1)
                         for u in np.linspace(-.5,.5,5)],axis=0)
        bg = cv2.resize(rng.uniform(90,220,(6,6)),(48,48))
        img = (bg*(1-alpha)+alpha*rng.uniform(35,75)).astype(np.uint8)
        jpg = cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(35,91))])[1]
        decoded = cv2.imdecode(jpg,0)
        w = np.maximum(110.-decoded,0)*(np.hypot(x-cx,y-cy)<r+5)
        errors.append([np.sum(w*(x-cx))/w.sum(),np.sum(w*(y-cy))/w.sum()])
    return np.array(errors)


def generate(rng,n,t,bank,jitter=False):
    a = np.column_stack([rng.uniform(6.5,9.5,n),rng.normal(2.65,.15,n),
                         rng.uniform(-1.55,1.55,n),rng.normal(49,4,n),
                         rng.normal(0,.22,n),rng.normal(0,.105,n)])
    p,v = launch(a)
    xyz = ph.flight(p,v,t)
    if jitter:
        # Approximate uncertainty of a release timestamp on a 30 Hz track.
        dt = rng.normal(.015,.034,(n,1,1)).clip(-.08,.08)
        xyz += dt*np.gradient(xyz,t,axis=1)
        xyz[:,:,2] -= 4.905*dt[:,:,0]**2
    C = rng.uniform([8,20,6],[17,40,16],(n,3))
    C[:,1] *= rng.choice([-1,1],n)
    look = p*.5-C
    pose = np.column_stack([np.arctan2(look[:,0],look[:,1]),
                            np.arctan2(-look[:,2],np.linalg.norm(look[:,:2],axis=1)),
                            np.log(rng.uniform(2000,4200,n))])
    pose = pose[:,None,:]+t[None,:,None]*rng.normal(0,[.06,.04,.03],(n,1,3))
    R = camera.rot(pose[:,:,0],pose[:,:,1])
    cam = np.einsum("ntij,ntj->nti",R,xyz-C[:,None])
    uv = cam[:,:,:2]/cam[:,:,2:]*np.exp(pose[:,:,2:])+[640,360]
    uv += rng.choice(bank,(n,len(t)))+rng.normal(0,.8,uv.shape)
    ref = p.copy()
    ref[:,:2] += rng.normal(0,.25,(n,2))
    if jitter:
        ref[:,:2] += rng.normal(0,.22,(n,2))
        uv += rng.normal(0,1.2,uv.shape)
        pose[:,:,:2] += rng.normal(0,.002,(n,1,2))
    ref[:,2] = 2.65
    return ref,C,pose,uv,a,v,ph.simulate(p,v)["made"].astype(int)

