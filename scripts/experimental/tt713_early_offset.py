"""Can a continual predictor anticipate the direction of a future strike error?"""
from pathlib import Path
from time import process_time
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from . import tt712_drive_history as H, tt678_followup_bank as R
from .tt4_transfer_trial import _read,_write,_hash

M,G = H.M,H.B.G
ROOT = Path('artifacts/tt713_early_offset')
PLAN = ROOT/'protocol.json'
SEED = 713178
N = 384


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    old = _read(R.BANK)['rows']
    ids = {r['case'][k] for r in old for k in ('id','parent')}
    assert len(old)==620
    for f in (M.PLAN,H.V.PLAN):
        d = _read(f)['deck']
        assert not ids.intersection(set(d['continuation_ids'])|{v['id'] for v in d['assessment']})
    files = [Path(__file__),Path(H.__file__),H.PLAN,R.BANK,M.F.MODEL,M.C.S.MODEL,
             M.C.O.MAP,Path(M.C.__file__),Path(G.__file__),M.PLAN,H.V.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Anticipate the TT699 signed tangent and radius five controls early. Train a ridge '
        'predictor on fixed random features of the public observation at +5. Use the cue as a '
        'secondary earlier check. The future targets are self-produced by the learned arm, optical '
        'drive and public ball estimate at +10. No private physics or scores enter training. Fit '
        'standardization and prior on 620 separate TT678 approaches. Predict, then update on each '
        'of 349 TT708 arrivals, then compare carried and frozen predictors chronologically on TT710. '
        'Also compare an updating learner initialized without prior data and a carried learner '
        'taught directly by binary legal/fault labels since TT708. Same TT678 feature scaling. '
        'Estimate warning at 50 mm, signed alignment and ranking against native outcomes. '
        'No action intervention or fresh starts.',
        gate='Use +5 offset prediction for early correction only if carried predictor finds >=12/24 '
        'TT710 faults in <=25% of offers, has fault AUC >=.75 and predicts the correct half-plane '
        'on >=75% of all 41 rim approaches. Report warning alignment and uncorrectable errors separately. '
        'Require lower pre-update mean squared vector error on the first 100 TT708 shots vs no prior '
        'and lower TT710 error than frozen to claim acquisition and adaptation on this proxy.'))


def targets(rows,model):
    values = []
    for i in range(0,len(rows),32):
        keys,state,sight = [],[],[]
        for r in rows[i:i+32]:
            h = r['history']
            x,q,ref = [np.array(h[24][k]) for k in ('x','q','ref')]
            prev = np.array(h[23]['q'])
            k = M.D.E.T.J.key(x,q,ref,prev)
            keys.append(model.actor.opt.predict(k[:6])[-50:])
            state.append(M.F.B.body(q,prev,ref))
            sight.append(x)
        z = G.projection(np.stack(state),np.stack(sight),np.stack(keys),model.actor,
                         model.limits,model.body,model.mapper)
        values.extend(np.c_[G.tangent(z),z[:,4]])
    return np.stack(values)


def features(history,age):
    i = 14+age
    current = history[i]
    x = next(np.array(a['x']) for a in history[i:13:-1] if a['x'] is not None and a['x'][4]<-.85)
    s = M.F.B.body(current['q'],history[i-1]['q'],current['ref'])
    t = (-1.53-x[1])/x[4]
    cross = np.array([t,x[0]+t*x[3],x[2]+t*x[5]-4.905*t*t])
    return np.r_[x,s,cross,np.abs(cross[1:]),abs(x[3]),x[0]*x[3]]


class Basis:
    def __init__(self,train):
        self.mean = train.mean(0)
        self.std = np.maximum(train.std(0),1.e-5)
        rng = np.random.default_rng(SEED)
        self.projection = rng.normal(size=(len(self.mean),N))/np.sqrt(len(self.mean))
        self.bias = rng.normal(size=N)*.45

    def encode(self,x):
        z = ((x-self.mean)/self.std).clip(-4,4)
        return np.c_[np.ones(len(x)),z,np.maximum(0.,z@self.projection+self.bias)]


class Learner:
    """One inverse covariance for the outputs observed together."""
    def __init__(self,x,y):
        self.inv = np.linalg.inv(x.T@x+4.*np.eye(x.shape[1]))
        self.w = self.inv@(x.T@y)

    def run(self,x,y):
        result = []
        for k,v in zip(x,y,strict=True):
            prediction = k@self.w
            result.append(prediction)
            gain = self.inv@k
            step = gain/(1.+k@gain)
            self.w += np.outer(step,v-prediction)
            self.inv -= np.outer(step,gain)
        return np.stack(result)


def error(z,y):
    return float(1.e6*np.mean(np.sum((z[:,:3]-y[:,:3])**2,axis=1)))


def assess(z,y,lost):
    correct = (z[:,:3]*y[:,:3]).sum(1)>0
    flag = z[:,3]>=.05
    rim = y[:,3]>=.06
    return dict(mse=error(z,y),flags=int(sum(flag)),caught=int(sum(flag&lost)),
                aligned=int(sum(correct&rim)),rim=int(sum(rim)),aligned_caught=int(sum(correct&flag&lost)),
                auc=float(roc_auc_score(lost,z[:,3])),rim_auc=float(roc_auc_score(rim,z[:,3])))


def experiment(rows,y,age):
    raw = np.stack([features(r['history'],age) for r in rows])
    x = Basis(raw[:620]).encode(raw)
    a,b = 620,969
    lost = np.array([not r['case']['paid'] for r in rows])
    warm = Learner(x[:a],y[:a])
    frozen = x[b:]@warm.w
    prior = warm.run(x[a:],y[a:])
    cold = Learner(x[:0],y[:0]).run(x[a:],y[a:])
    fault = Learner(x[:0],lost[:0,None].astype(float)).run(x[a:],lost[a:,None].astype(float))[:,0]
    scored = {}
    for role,z in [('carry',prior[b-a:]),('cold',cold[b-a:]),('frozen',frozen)]:
        scored[role] = assess(z,y[b:],lost[b:])
    first = [error(z[:100],y[a:a+100]) for z in (prior,cold)]
    v = scored['carry']
    advance = v['caught']>=12 and v['flags']<=86 and v['auc']>=.75 and v['aligned']>=.75*v['rim']
    return dict(scores=scored,binary_auc=float(roc_auc_score(lost[b:],fault[b-a:])),
                early_mse=first,advance=advance,adaptation=first[0]<first[1] and v['mse']<scored['frozen']['mse'])


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    report = H.ROOT/'summary.json'
    src = _read(report)
    assert src['protocol']==_hash(H.PLAN)
    rows = _read(R.BANK)['rows']
    for role in ('practice','transfer'):
        batch,meta = H.collect(role)
        assert meta['files']==src['results'][role]['files']
        rows.extend(batch)
    assert len(rows)==1313
    start = process_time()
    with np.load(M.BANK) as data:
        y = targets(rows,M.Model(data))
    assert [r['rim'] for r in rows[620:]]==(y[620:,3]>=.06).tolist()
    result = {str(t):experiment(rows,y,t) for t in (5,0)}
    print(result)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),history=_hash(report),results=result,cpu=process_time()-start))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
