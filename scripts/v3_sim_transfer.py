"""Train exclusively on simulated trajectories. Real outcomes are evaluation only."""
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v3_synthetic import generate, noise_bank, launch, camera, ph
import numpy as np
from v2_data import rows, ROOT
from v3_metrics import metrics

T = np.arange(13)/30


def features(ref,C,pose,uv,roll):
    n = len(C)
    R = camera.rot(pose[:,:,0],pose[:,:,1],roll[:,None,None])
    d = np.linalg.norm(ref[:,:2],axis=1)
    bearing = np.arctan2(ref[:,1],ref[:,0])
    a = np.column_stack([d,ref[:,2],bearing,np.full(n,49.),np.zeros((n,2))])
    p,v = launch(a)
    delta = ph.flight(p,v,T)-C[:,None]
    projected = np.einsum("ntij,ntj->nti",R,delta)
    ray = (uv-[640,360])/np.exp(pose[:,:,2:])
    offset = ray*projected[:,:,2:]-projected[:,:,:2]
    # Meter-scale differences from a nominal centered shot. No future smoothing.
    return np.column_stack([ref,C,d,bearing]),offset


def real():
    rs = []
    for r in rows(season=False):
        ts = r["shot"]["track"][0]
        if len(ts)>=13 and np.max(abs(ts[:13]-T))<1e-7:
            rs.append(r)
    shots = [r["shot"] for r in rs]
    C,roll = map(np.array,zip(*(s["C"] for s in shots)))
    pose,uv = [np.stack([s["track"][i][:13] for s in shots]) for i in (1,2)]
    x = features(np.stack([s["p_ref"] for s in shots]),C,pose,uv,roll)
    return x,np.array([r["make"] for r in rs]),rs


def design(x,k):
    return np.column_stack([x[0],x[1][:,:k].reshape(len(x[0]),-1)])


def main(jitter=False):
    n = 24000

    batches = [generate(np.random.default_rng(432 if count==n else 433),count,T,noise_bank(seed),jitter=jitter and count==n) for count,seed in [(n,31),(4000,90)]]
    ref,C,pose,uv,a,v,y = [np.concatenate(z) for z in zip(*batches)]
    sim = features(ref,C,pose,uv,np.zeros(len(ref)))
    realx,truth,rs = real()
    print("real",len(rs),len(set(r["game"] for r in rs)),truth.mean(),flush=True)
    goals = np.column_stack([v,a[:,3:],y])
    sy = StandardScaler().fit(goals[:n])
    saved = {}
    for k in (1,4,7,13):
        x = design(sim,k)
        sx = StandardScaler().fit(x[:n])
        model = MLPRegressor(hidden_layer_sizes=(96,48),early_stopping=True,max_iter=100,random_state=22)
        model.fit(sx.transform(x[:n]),sy.transform(goals[:n]))
        for name,test,outcome in (("synthetic",x[n:],y[n:]),("real",design(realx,k),truth)):
            q = sy.inverse_transform(model.predict(np.clip(sx.transform(test),-5,5)))
            print(k,name,metrics(outcome,q[:,-1].clip(0,1)),flush=True)
            if name=="synthetic":
                print("MAE",abs(q[:,:-1]-goals[n:,:-1]).mean(0))
            else:
                saved[f"frame{k}"] = q
    tag = "_jitter" if jitter else ""
    np.savez(ROOT/f"data/v3_transfer_physics{tag}.npz",**saved,y=truth,
             clip=[r["path"] for r in rs],games=[r["game"] for r in rs])


if __name__=="__main__":
    with threadpool_limits(limits=2):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--jitter",action="store_true")
        main(parser.parse_args().jitter)



