"""Practice-only measurement of timing and speed changes on one attained movement."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt1006_stroke_transport as G
from .tt4_transfer_trial import _read, _write, _hash

T = G.T
ROOT = Path('artifacts/tt1008_dilation')
PLAN = ROOT/'protocol.json'
ROLES = ('phase','speed','dilation','centered','causal')
STEPS = np.array([-.20,-.08,.08,.20])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),T.PLAN,T.ROOT/'summary.json',T.TEST,T.FIXTURE,
             Path(T.__file__),Path(G.__file__),G.PLAN,G.ROOT/'summary.json']
    files.extend(Path(job['f']) for job in _read(T.PLAN)['jobs'])
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(pins=pins,roles=ROLES,steps=STEPS.tolist(),
        method='Control six on each of 53 TT969 unusual approaches. Offline rehearsal '
            'of the recorded motor drive with live encoder feedback from TT951. '
            'Separate resampling phase from multiplying joint velocity, reference '
            'error and rate about the attained joint angle. Change playback about '
            'the decision or about the optical intercept. The fifth condition '
            'approximates a phase change using only the present and previous drive '
            'samples plus the local speed change. The archived motor continuation '
            'is used by this diagnosis. No learned readout, live score, training '
            'examples or planning in play. This asks about motor authority.',
        gate='Require >=51/53 reference agreements and >=12/23 rescued native '
             'faults across the four speed changes for one representation '
             'to justify a separate learning study. Report total coverage and '
             'paired losses for each change. No threshold selection.'))


def transforms(d,q,t,gain):
    n = len(d)
    # d = u + Kq q + Kv velocity + Ke (reference - q).
    # Keep the angular origin fixed while dilating the other terms.
    moving = d-q@gain[:,:5].T
    j = np.arange(T.N)+.5
    offset = np.clip(j*STEPS[:,None],-1.5,1.5)
    centered = np.clip((j-t)*STEPS[:,None],-1.5,1.5)
    def sample(a,lag):
        ix = np.clip(lag+np.arange(T.N),0,n-1)
        low = np.floor(ix).astype(int)
        high = np.minimum(low+1,n-1)
        return a[low]+(ix-low)[:,:,None]*(a[high]-a[low])
    alpha = STEPS[:,None,None]
    raw = sample(d,offset)
    plain = sample(d,np.zeros((1,T.N)))
    speed = plain+alpha*sample(moving,np.zeros((1,T.N)))
    dilated = raw+alpha*sample(moving,offset)
    fixed = sample(d,centered)+alpha*sample(moving,centered)
    prior = sample(d,-np.ones((1,T.N)))
    causal = speed+offset[:,:,None]*(plain-prior)
    return np.concatenate([raw,speed,dilated,fixed,causal])


def build():
    with np.load(T.TEST) as f:
        gain = f['gain']
    batch = []
    for job in _read(T.PLAN)['jobs']:
        pt = _read(Path(job['f']))['points'][job['j']]
        for case in job['cases']:
            w = pt['windows'][case['k']]
            h = w['ticks']
            q = np.array([v['q'][:5] for v in h[T.CUT:]])
            t = G.VIEW(h[T.CUT]['x'])[0]
            u = np.array(pt['actions'][w['t']+T.CUT:w['t']+len(h)])[:,:5]
            s = np.array([T.H.U.Body.body(v['q'],h[j-1]['q'],v['ref'])
                          for j,v in enumerate(h[T.CUT:],T.CUT)])
            d = u+s@gain.T
            batch.append(transforms(d,q,t,gain))
    return np.stack(batch)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    batch = build()
    assert batch.shape==(53,len(ROLES)*len(STEPS),T.N,5)
    y,paid = T.evaluate(batch)
    prior = y[:,0]
    agree = int(np.sum(prior==paid))
    assert agree==_read(T.ROOT/'summary.json')['agreement']
    z = y[:,1:].reshape(53,len(ROLES),len(STEPS))
    stats = {name:G.summarize(v,paid) for name,v in zip(ROLES,z.transpose(1,0,2))}
    for name,v in zip(ROLES,z.transpose(1,0,2)):
        stats[name]['confirmed'] = int((v.any(1)&~paid&~prior).sum())
    reachable = int(y[~paid,1:].any(1).sum())
    retained = [name for name,s in stats.items() if s['confirmed']>=12 and agree>=51]
    print(agree,stats,reachable,retained,round(process_time()-start,2),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,steps=STEPS.tolist(),
        agreement=agree,paid=paid.tolist(),prior=prior.tolist(),awards=z.tolist(),stats=stats,
        accessible=reachable,advance=retained,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
