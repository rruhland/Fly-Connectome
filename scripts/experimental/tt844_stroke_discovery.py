"""Find new motor demonstrations on the two openings missed even by the teacher."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt843_opening_exploration as E, tt839_anticipated_offset as F
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,S,O,H = E.A,E.S,E.O,F.E.H
ROOT = Path('artifacts/tt844_stroke_discovery')
PLAN = ROOT/'protocol.json'
N = 24
SEEDS = list(range(8440,8448))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(E.ROOT/'summary.json')
    files = [Path(m.__file__) for m in (E,E.F,F,H,H.C.H,H.C,H.C.O,O,S,A)]
    files += [Path(__file__),E.ROOT/'summary.json',E.ROOT/'resume.json',E.PLAN,H.C.S.MODEL,H.C.O.MAP]
    cases = []
    for r in s['rows']:
        if r['paid'] or any(v['legal'] for v in r['arms'].values()):
            continue
        f = E.path(r['i'])
        assert _hash(f)==r['digest']
        c = _read(f)['case']
        files.extend([f,Path(c['origin'])])
        cases.append(c)
    assert len(cases)==2
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=cases,seeds=SEEDS,method='Offline demonstration discovery for two '
        'historical opening failures. Reproduce actual command prefix to first '
        'cue. Recorded public sight at +10 or +14 after late bounce supplies '
        'the training flight. Learn a smooth direct command sequence via '
        'cross-entropy search in the learned TT691 arm model from measured '
        'body and TT395 optical paddle. No solver state. Seek central strike '
        'and playable departure. Eight independent starts with 16 generations '
        'of 160 candidates. Evaluate one final rate sequence per start on '
        'native physics through award and independently reissue. Earlier data '
        'and previous TT843 failures seen. This is a training teacher only. '
        'Later vision is privileged relative to onset and cannot enter play.',
        gate='Both assignments need >=1 actual return from the eight, and '
        'at least two successes overall reissued exactly before acquiring '
        'a new movement family. Report nominal and actual support and cost.'))


def paths(m,state,commands):
    s = np.broadcast_to(state,(len(commands),15))
    stride,lo,hi = [v[:5] for v in m.limits]
    path = [s[:,:5]]
    for u in commands.transpose(1,0,2):
        ref = s[:,:5]+s[:,10:]
        inc = np.clip(ref+u*stride,lo,hi)-ref
        s = H.C.H.step(s,inc,m.motor)
        path.append(s[:,:5])
    return np.stack(path,axis=1)


def cost(m,state,commands,j,x):
    q = paths(m,state,commands)[:,j:j+11]
    z = H.C.strike(np.broadcast_to(x,(len(q),6)),m.mapper.predict(q.reshape(-1,5)).reshape(len(q),11,6))
    off,dist,n,vel = z[:,1:4],z[:,4],z[:,5:8],z[:,18:21]
    gap = (off*n).sum(1)-.023
    y = x[1]+x[4]*z[:,0]
    width = x[0]+x[3]*z[:,0]
    vx,vy,vz = vel.T
    target_vx = -width*1.6
    target_vy = (.88-y)/.565
    err = ((vx-target_vx)/.52)**2+((vy-target_vy)/.45)**2+((vz-2.64)/.36)**2
    loss = (gap/.009)**2+(dist/.038)**2+(np.maximum(0.,dist-.052)/.008)**2+err
    return loss+.3*np.mean(commands**2,axis=(1,2)),z


def train(m,h,base,seed):
    state = H.F.B.body(h[14]['q'],h[13]['q'],h[14]['ref'])
    j = 14 if h[24]['x'][5]<-1 else 10
    x = np.array(h[14+j]['x'])
    assert x[4]<-.85
    rng = np.random.default_rng(seed)
    # Eight overlapping temporal basis functions per joint.
    basis = np.exp(-.5*((np.arange(N)[:,None]-np.linspace(0,N-1,8))/1.9)**2)
    basis /= basis.sum(1,keepdims=True)
    center,cov = np.zeros(40),.50**2*np.eye(40)
    best = None
    record = []
    for t in range(16):
        z = center+rng.normal(size=(160,40))@np.linalg.cholesky(cov).T
        z[0] = center
        tape = np.clip(base+basis@z.reshape(-1,8,5),-.8,.8)
        score,hit = cost(m,state,tape,j,x)
        ids = score.argsort()[:18]
        k = ids[0]
        if best is None or score[k]<best[0]:
            best = float(score[k]),tape[k].copy(),hit[k].copy()
        record.append(best[0])
        elite = z[ids]
        center = elite.mean(0)
        cov = .48*cov+.52*np.cov(elite.T)+.035**2*np.eye(40)
    return dict(seed=seed,clock=j,curve=record,anticipated=best[2].tolist(),
                tape=np.c_[best[1],np.zeros(N)].tolist())


def trial(m,c):
    p = _read(Path(c['origin']))['points'][c['point']]
    w = p['windows'][0]
    t = w['t']
    h = w['pre']+w['ticks']
    a = S.M.WORLD[0][0]
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    for u in p['actions'][:t]:
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
    assert a.joints.tolist()==h[14]['q']
    state = O.save(a)
    trials = []
    base = np.array(p['actions'][t:t+N])[:,:5]
    assert not O.branch(c,state,np.c_[base,np.zeros(N)])['legal']
    now = process_time()
    proposals = [train(m,h,base,seed) for seed in SEEDS]
    training = process_time()-now
    for r in proposals:
        tape = np.array(r['tape'])
        native = O.branch(c,state,tape)
        assert native==O.branch(c,state,tape)
        trials.append(dict(r,replay=native))
    return dict(case=c,prefix=digest_json(p['actions'][:t]),training=training,rows=trials)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    S.C.worker([2])
    S.M.WORLD[0][0].max_steps = 1000000
    m = F.D.Motor()
    scores,files,cpu = [],{},0.
    for c in p['cases']:
        f = ROOT/f"train-{c['idx']:02}.json.gz"
        if not f.exists():
            now = process_time()
            with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
                out = trial(m,c)
            _write(f,dict(out,protocol=_hash(PLAN),cpu=process_time()-now))
        z = _read(f)
        assert z['case']==c and z['protocol']==_hash(PLAN)
        scores.append(sum(r['replay']['legal'] for r in z['rows']))
        files[f.name] = _hash(f)
        cpu += z['cpu']
        print(c['idx'],scores[-1],[round(v['curve'][-1],2) for v in z['rows']],z['cpu'],flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,scores=scores,advance=min(scores)>0,cpu=cpu))


if __name__=='__main__':
    globals()[sys.argv[1]]()
