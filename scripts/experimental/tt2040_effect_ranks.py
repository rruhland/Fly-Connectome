"""Does the quality of failed movements improve the choice among 62 actions?"""
from pathlib import Path
from functools import lru_cache
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from . import tt2036_lift_transfer as H
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2040_effect_ranks')
PLAN = ROOT/'protocol.json'
W,S,N = H.W,H.S,H.W.N
MODES = ['online','frozen','binary','cold','shuffled','wins','losses','prior']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not (ROOT/"summary.json").exists()
    paths = [Path(m.__file__) for m in (H,W,S,H.C,W.M)]
    paths += [Path(__file__),H.PLAN,H.ROOT/'summary.json']
    for src,n in ((W,3),(H.C,4),(H,4)):
        paths += [src.ROOT/f'part-{i}.{k}' for i in range(n) for k in ('npz','json')]
    paths += [s.ROOT/'summary.json' for s in W.GROUPS[:3]]
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),modes=MODES,
        method='Predict a vector of physical qualities of contact and departure '
        'as auxiliary targets during practice. Learn a shared mapping from '
        'out-of-launch predictions to legal awards via extremely randomized trees. '
        'Compare to the same calibration of award features only and TT2036. '
        'No physical labels or candidate simulation at runtime. One onset readout, '
        'actual chosen outcome only, carry across 87 archived arrivals. Use '
        'TT1951 residual conditioning and its switch rule. Earlier 133 training '
        'rows include inputs used to generate some programs. Do not treat those '
        'internal predictions as an independent test. No training on later 87.',
        gate='Seek at least 61 of 87, <=3 losses vs ordinary, more than binary, '
        'cold and shuffled and no decline vs frozen. Check 16 low, 7 deep and 11 '
        'repeated switches. A live pilot must also test online advantage.'))


def training():
    rows,d = W.load()
    data = {}
    for name in ('legal','approach','exit','landing'):
        blocks = [d[name][:N,0]]
        for module in (H.C,H):
            parts = []
            for slot in range(4):
                with np.load(module.ROOT/f'part-{slot}.npz') as f:
                    parts.append(f[name])
            blocks.append(np.stack(parts,axis=1).reshape(-1,*parts[0].shape[1:])[:N])
        data[name] = np.concatenate(blocks,axis=1)
    source = [r for s in W.GROUPS[:3] for r in _read(s.ROOT/'summary.json')['rows']]
    assert [r['prefix'] for r in source]==[r['prefix'] for r in rows[:N]]
    flip = -np.array([W.M.side(r['onset']) for r in source])[:,None]
    # Map both wings to positive x and point the normal toward the opponent.
    a,v,y = data['approach'],data['exit'],data['legal'].astype(float)
    rel = a[:,:,1:4]-a[:,:,4:7]
    normal = a[:,:,7:10]*np.sign(a[:,:,8:9])
    proj = rel-normal*(rel*normal).sum(2,keepdims=True)
    radius = np.linalg.norm(proj,axis=2)
    gap = np.linalg.norm(rel,axis=2)
    touch = a[:,:,18]
    # All variables below are training labels. Zero marks absent departure.
    features = np.stack([y,touch,(radius<=.065)*touch,radius,gap,proj[:,:,0]*flip,proj[:,:,2],
        normal[:,:,0]*flip,normal[:,:,2],v[:,:,2]*flip,v[:,:,3],v[:,:,4],np.abs(v[:,:,2]),
        np.maximum(0.,.1-radius),np.clip(data['landing'][:,:,1],-1.4,1.4),
        touch*(v[:,:,3]>2.),(v[:,:,1]>0)*np.exp(-((v[:,:,3]-4.)/2)**2)],axis=-1)
    assert np.isfinite(features).all() and features.shape[:2]==(133,62)
    return d['onset'][:N],features,np.array([r['launch'] for r in source])


def fit(x,labels):
    base = labels.mean(0)
    k = np.exp(-((x[:,None]-x[None])**2).sum(2)/18.)
    inv = np.linalg.inv(k+.35*np.eye(len(x)))
    return base,inv@(labels.reshape(len(x),-1)-base.ravel())


def evidence(x,labels,model,batch):
    base,coef = model
    k = np.exp(-((batch[:,None]-x[None])**2).sum(2)/18.)
    mean = base+(k@coef).reshape(len(batch),*base.shape)
    ix = np.argsort(-k,axis=1,kind='stable')[:,:8]
    close = labels[ix]
    other = mean[:,:,0]
    features = [(other-other[:,:1]),(other-other.max(1,keepdims=True)),
                np.broadcast_to(np.arange(other.shape[1])==0,other.shape),
                np.broadcast_to(k.max(1,keepdims=True),other.shape)]
    return np.concatenate([np.stack(features,axis=-1),mean,close.mean(1),
        close.std(1),np.broadcast_to(base,mean.shape)],axis=-1)


def learn(x,labels,groups):
    # The trees see predictions only on entire launches omitted by their readout.
    block = np.unique(groups,return_inverse=True)[1]%8
    records = np.empty((*labels.shape[:2],4+4*labels.shape[2]))
    for j in range(8):
        test = block==j
        xx,v = x[~test],labels[~test]
        records[test] = evidence(xx,v,fit(xx,v),x[test])
    model = ExtraTreesRegressor(n_estimators=96,min_samples_leaf=24,max_features=.5,
                               n_jobs=1,random_state=20401212)
    model.fit(records.reshape(-1,records.shape[-1]),labels[:,:,0].ravel())
    return fit(x,labels),model


@lru_cache(maxsize=3)
def calibration(mode):
    x,labels,groups = training()
    if mode=='binary':
        labels = labels[:,:,:1]
    if mode=='shuffled':
        labels = np.random.default_rng(20401212).permutation(labels)
    return x,labels,*learn(x,labels,groups)


class Credit(S.Credit):
    def __init__(self,x,y,mode):
        if mode in ('cold','prior'):
            super().__init__(x,y,mode)
            return
        xx,l,self.readout,self.model = calibration(mode if mode in ('binary','shuffled') else 'online')
        np.testing.assert_array_equal(x,xx)
        if mode!='shuffled':
            np.testing.assert_array_equal(l[:,:,0],y)
        super().__init__(x,l[:,:,0],'all')
        self.mode = mode
        self.labels = l

    def initial(self,q):
        if self.mode in ('cold','prior'):
            return self.base+(self.kernel(q[None],self.x)@self.coef)[0]
        a = evidence(self.x,self.labels,self.readout,q[None])[0]
        return self.model.predict(a)

    def predict(self,q):
        return self.initial(q)+super().predict(q)-(self.base+(self.kernel(q[None],self.x)@self.coef)[0])

    def feedback(self,q,k,win):
        if self.mode in ('frozen','prior') or self.mode==('losses' if win else 'wins'):
            return
        self.memory.append((q,k,float(win)-self.initial(q)[k]))


def evaluate(x,y,mode,actor=Credit):
    controller = actor(x[:N],y[:N],mode)
    actions,best = [],[]
    for q,v in zip(x[N:],y[N:],strict=True):
        k,j = controller.choose(q)
        actions.append(k)
        best.append(j)
        controller.feedback(q,k,v[k])
    paid = y[np.arange(N,len(y)),actions]
    offered = y[np.arange(N,len(y)),best]
    prior = y[N:,0]
    src = _read(H.T.G.M.ROOT/'summary.json')['rows']
    stats = {k:int(paid[[test(r) for r in src]].sum()) for k,test in [
        ('low',lambda r:r['projected'][1]<1.),('deep',lambda r:r['v']['depth']>=1.1),
        ('repeat',lambda r:r['previous_multiple'] and r['multiple'])]}
    return dict(paid=int(paid.sum()),saved=int((paid&~prior).sum()),lost=int((~paid&prior).sum()),
        ranked=int((offered&~prior).sum()),changes=int(np.count_nonzero(actions)),
        actions=actions,best=best,**stats)


def report():
    _,x,old,new,_ = H.load()
    y = np.hstack([old,new])
    result = {m:evaluate(x,y,m) for m in MODES}
    a = result['online']
    passed = a['paid']>=max(61,result['frozen']['paid']) and a['lost']<=3 and all(
        a['paid']>result[k]['paid'] for k in ('binary','cold','shuffled'))
    return dict(plan=_hash(PLAN),results=result,passed=passed)


if __name__=='__main__':
    design()
    s = report()
    _write(ROOT/'summary.json',s)
    for k,v in s['results'].items():
        print(k,{m:a for m,a in v.items() if m not in ('actions','best')})
