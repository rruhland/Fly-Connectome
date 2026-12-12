"""Binary training from the low projected crossing at the final visual cue."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt949_population_learning as W,tt957_mixed_practice as F,tt830_low_sighting as H
from .tt4_transfer_trial import _read,_write,_hash

A,G,S = W.A,F.G,W.S
ROOT = Path('artifacts/tt959_low_feedback')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(H.__file__),Path(W.__file__),W.PLAN]
    jobs = {}
    seen = set()
    pins = _read(W.PLAN)['pins']
    for tag,src,name in [('practice',F,'early'),('older',G,'combined'),('high',F.Y,'early')]:
        p = _read(src.PLAN)
        pins.update(p['pins'])
        r = src.ROOT/f'{name}.json'
        files.extend([src.PLAN,r])
        todo = []
        for i,h in zip(p['indices'],_read(r)['files'],strict=True):
            f = src.ROOT/f'{name}-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            for j,pt in enumerate(_read(f)['points']):
                cases = []
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    v = H.view(w['ticks'][10]['x']) if len(w['ticks'])>10 else None
                    if v is not None and v[2]<1.02:
                        cases.append(dict(k=k,view=v.tolist(),paid=c['legal'],opening=(not k)))
                if cases:
                    if tag=='practice':
                        seen.add(pt['card']['id'])
                    else:
                        assert pt['card']['id'] not in seen
                    todo.append(dict(job=dict(f=str(f),j=j,tag=tag),cases=cases))
        jobs[tag] = todo
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=jobs,seed=959121226,
        method='Among the 124 graded TT957 approaches, 22 with public '
        'crossing under 1.02 m at +10 accounted for 13 of 24 faults. '
        'Fit one pooled five-joint change with two temporal components '
        'at this time using TT949 binary population updates, no teacher '
        'scores. Evaluate on disjoint TT919 combined and TT934 early '
        'practice games including all 23 low approaches. Historical '
        'training only. No real game credit.',
        gate='Require >=21/22 reference agreements, >=4 net gain, '
        'at most one lost win and better than reversal on practice. '
        'If so, test transfer once, >=22/23 agreements, at least '
        'three net wins, no opening loss, at most one lost win '
        'and better than reversal. No tuning.'))


def inputs(m,pt,k):
    w = pt['windows'][k]
    h = w['ticks']
    q,prev,ref = map(np.array,(h[10]['q'],h[9]['q'],h[10]['ref']))
    d = np.zeros((20,5))
    for j,v in enumerate(h[10:30],10):
        body = A.L.D.F.B.body(v['q'],h[j-1]['q'],v['ref'])
        d[j-10] = np.asarray(pt['actions'][w['t']+j][:5])+m.actor.gain@body
    return d,(m.actor.gain,q,prev,ref,m.limits[0])


def bank(a,m,jobs):
    grades,labels = [],[]
    with G.context(a),S.C.NEAR.local.partner.enabled([]):
        for b in jobs:
            pt = A.episode(b['job'])
            a.launch(pt['shot'],card=pt['card'])
            a.partner.reset(seed=pt['card']['seed'])
            env = W.SimpleNamespace(engine=W.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
            t = 0
            for c in b['cases']:
                w = pt['windows'][c['k']]
                while t<w['t']+10:
                    end,cap,_ = A.O.advance(a,np.array(pt['actions'][t]))
                    assert not end and not cap
                    t += 1
                grades.append(W.frozen_episode(a,env,m,pt,c))
                labels.append(int(c['paid']))
    return grades,np.array(labels)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with W.B.context(),patch.object(A,'inputs',inputs):
        A.L.compiled()
        S.C.worker([2])
        a = S.M.WORLD[0][0]
        a.max_steps = 1000000
        m = G.motor('combined')
        timer = process_time()
        result = {}
        for tag,jobs in p['jobs'].items():
            grades,labels = bank(a,m,jobs)
            old = W.batch(grades,np.zeros((1,2,5)))[:,0]
            agree = int(sum(labels==old))
            print(tag,len(old),agree,sum(old),flush=True)
            if tag=='practice':
                if agree<21:
                    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),agree=agree,advance=False))
                    return
                z,history = W.learn(grades,old,p['seed'])
                _write(ROOT/'fit.json.gz',dict(history=history,z=z.tolist(),protocol=_hash(PLAN)))
            rows = W.batch(grades,np.stack([0*z,z,-z])).tolist()
            lost = sum(r[0]>r[1] and c['opening'] for r,c in zip(rows,
                      [c for b in jobs for c in b['cases']],strict=True))
            s = W.score(rows)
            print(tag,s,lost,flush=True)
            result[tag] = dict(s=s,rows=rows,agree=agree,lost=lost)
            if tag=='practice' and (s['net']<4 or s['lost']>1 or s['new']<=s['rev']):
                break
    ok = False
    if 'high' in result:
        held = [result[k] for k in ('older','high')]
        s = W.score(sum((r['rows'] for r in held),[]))
        ok = sum(r['agree'] for r in held)>=22 and s['net']>=3 and s['lost']<=1 and (
            s['new']>s['rev'] and not any(r['lost'] for r in held))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),fit=_hash(ROOT/'fit.json.gz'),
           result=result,advance=ok,cpu=process_time()-timer))


if __name__=='__main__':
    globals()[sys.argv[1]]()
