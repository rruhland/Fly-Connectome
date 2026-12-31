"""CL1959. Acquire a first-divergence value estimate from matched practice only."""
from time import process_time
import numpy as np

from . import field_rates_score as a, field_rates_train as parent
from . import soft_contact_train as t, soft_contact_choice as choice
from . import soft_contact_score as score, field_drops as d, field_court as c

IDS = (195906,195908,195909)


def utility(rows):
    def value(r):
        p = r["power"]
        grade = 1.85*(p>0)+1.45*(p>1)+1.4*max(0,p-2)+.15*r["strict"]
        cost = .008*r["coast"]+.011*r["measured"][3]+.0001*r["measured"][2]
        return grade-cost
    return np.array([value(r) for r in rows])


def examples(rng,n):
    x = d.draw(rng,n,60,"desk")
    prior = np.load(t.PARENT)["weights"]
    _, (z0,u0,active,gap,speed) = parent.play(x,prior,trace=True)
    base = utility(score.audit(x,z0,u0,active))
    different = np.zeros_like(active)
    gains = [np.zeros_like(base)]
    for k in IDS:
        w = np.load(t.ROOT/f"motor-{k}.npz")["weights"]
        _, (z,u,v) = t.play(x,w,parent=prior,trace=True,reserve=k!=IDS[0],deferred=k==IDS[-1])
        gains.append(utility(score.audit(x,z,u,v))-base)
        different |= np.any(u0!=u,axis=2)
    ix = np.flatnonzero(different.any(axis=1))
    onset = np.argmax(different,axis=1)
    memory = choice.Memory(n)
    features = np.empty((n,128))
    ref = np.zeros((n,3))
    rate, q = ref.copy(), ref.copy()
    prev = q.copy()
    for j in range(1+int(onset.max())):
        memory.add(ref,rate,q,q-prev,gap[:,j],speed[:,j],active[:,j])
        now = ix[onset[ix]==j]
        if len(now):
            features[now] = memory.values(now)
        rate = u0[:,j,1:4]-ref
        ref = u0[:,j,1:4]
        prev,q = q,np.rint(z0[:,j,-1,2:5])
    return features[ix],np.stack(gains,axis=1)[ix]


def train(x,y,seed):
    from sklearn.ensemble import ExtraTreesRegressor
    model = ExtraTreesRegressor(n_estimators=64, max_depth=12, min_samples_leaf=42,
                                max_features=.45, random_state=seed,n_jobs=1).fit(x,y)
    trees = [e.tree_ for e in model.estimators_]
    def pad(arrays):
        width = max(len(v) for v in arrays)
        ret = np.zeros((len(arrays),width,*arrays[0].shape[1:]),dtype=arrays[0].dtype)
        for i,v in enumerate(arrays):
            ret[i,:len(v)] = v
        return ret
    out = dict(feature=pad([q.feature for q in trees]),
               threshold=pad([q.threshold for q in trees]),
               left=pad([q.children_left for q in trees]),
               right=pad([q.children_right for q in trees]),
               value=pad([q.value[:,:,0] for q in trees]),width=x.shape[1])
    check = choice.Trees(**out)
    np.testing.assert_allclose(check.score(x[:512]),model.predict(x[:512]),rtol=0,atol=1e-12)
    return out


def main():
    cpu = process_time()
    seed = 195912
    rng = np.random.default_rng(seed)
    batches = []
    for i in range(64):
        batches.append(examples(rng,256))
        if i%8==7:
            print("drops",(i+1)*256,"cpu",round(process_time()-cpu,1),flush=True)
    x, y = (np.vstack(v) for v in zip(*batches))
    print("differences",len(x),"mean",y.mean(axis=0),"oracle",y.max(axis=1).mean(),flush=True)
    for tag,obs,outcomes in [("full",x,y),("instant",x[:,:18],y),("wrong",x,rng.permutation(y))]:
        data = train(obs,outcomes,seed)
        with (t.ROOT/f"choice-{tag}.npz").open("xb") as f:
            np.savez_compressed(f,**data)
    with (t.ROOT/"choice-practice.npz").open("xb") as f:
        np.savez_compressed(f,features=x,utility=y,seed=seed,cpu=process_time()-cpu)


if __name__=="__main__":
    main()
