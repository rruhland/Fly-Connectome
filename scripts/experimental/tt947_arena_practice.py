"""Validate isolated practice initialized by arena replay against actual awards."""
from pathlib import Path
from types import SimpleNamespace
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt946_shared_drive as Q,tt943_memory_type as W
from .tt4_transfer_trial import _read,_write,_hash

J,L = W.Q,Q.L
G,S,O,P,R = J.G,J.S,J.O,J.P,J.R
ROOT = Path('artifacts/tt947_arena_practice')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(J.PLAN)['pins']
    pins.update(_read(Q.PLAN)['pins'])
    files = [Path(__file__),W.PLAN,J.PLAN,J.ROOT/'summary.json',Q.PLAN,Q.ROOT/'summary.json']
    extra = {}
    for i,h in enumerate(_read(J.ROOT/'summary.json')['files']):
        f = W.path(i)
        assert _hash(f)==h
        files.append(f)
        r = _read(f)['r']
        extra[r['job']['f'],r['job']['j'],r['k']] = str(f)
    jobs = {}
    for r in _read(Q.W.ROOT/'summary.json')['rows']:
        b = r['job']
        if b['tag'] not in ('trio','combined'):
            continue
        v = jobs.setdefault((b['f'],b['j']),dict(job=b,cases=[]))
        v['cases'].append(dict(k=r['k'],paid=r['paid'],extra=extra.get((b['f'],b['j'],r['k']))))
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=list(jobs.values()),
        method='TT946 public reconstruction stopped after six false losses. '
        'Evaluate a different training environment. Play archived actions '
        'through +7 in the actual court. Internally fork into TT29 isolated '
        'rally physics with the same body and ball. The training motor '
        'sees only encoders and reference and evaluates a previously '
        'recorded drive. The arena returns a scalar binary award. No '
        'simulator snapshot or hidden observations are fed to the motor. '
        'Compare to 29 real outcomes and 39 real TT943 command tapes. '
        'No score from this test counts as a rally.',
        gate='Require at least 28/29 original feedback labels, 37/39 '
        'TT943 command labels, and preserve direction of the TT943 net '
        'benefit for training use. Confirm any new policy separately '
        'under live camera and unmodified native opponent.'))


def inputs(m,pt,k):
    w = pt['windows'][k]
    q,prev,ref = map(np.array,(w['ticks'][7]['q'],w['ticks'][6]['q'],w['ticks'][7]['ref']))
    d = np.zeros((20,5))
    for j,v in enumerate(w['ticks'][7:27],7):
        body = L.D.F.B.body(v['q'],w['ticks'][j-1]['q'],v['ref'])
        d[j-7] = np.asarray(pt['actions'][w['t']+j][:5])+m.actor.gain@body
    return d,(m.actor.gain,q,prev,ref,m.limits[0])


def rewards(env,d,args):
    scores,_ = L.grade(env,d,*args)
    return scores[:,1].astype(int)


def validate(a,env,m,pt,c):
    k = c['k']
    d,args = inputs(m,pt,k)
    np.testing.assert_array_equal(a.joints,args[1])
    anchor = int(rewards(env,d[None],args)[0])
    extra = []
    if c['extra']:
        tape = np.zeros((3,20,5))
        rows = _read(Path(c['extra']))['rows']
        for j,r in enumerate(rows):
            block = np.array(r['tape'][7:27])[:,:5]
            tape[j,:len(block)] = block
        pred = rewards(env,tape,(np.zeros_like(args[0]),*args[1:]))
        extra = [[int(r['replay']['legal']),int(v)] for r,v in zip(rows,pred,strict=True)]
    return dict(c=c,anchor=anchor,extra=extra)


def episode(job):
    g = _read(Path(job['f']))
    return g['point'] if 'point' in g else g['points'][job['j']]


def replay(a,b,m,fn):
    job = b['job']
    pt = episode(job)
    family = R.family if job['tag']=='trio' else G.Z.family
    with G.context(a),patch.object(P,'family',family),S.C.NEAR.local.partner.enabled([]):
        a.launch(pt['shot'],card=pt['card'])
        a.partner.reset(seed=pt['card']['seed'])
        env = SimpleNamespace(engine=SimpleNamespace(predict=L.F.native.Rollout(a,1)))
        cursor = 0
        rows = []
        for c in b['cases']:
            limit = pt['windows'][c['k']]['t']+7
            while cursor<limit:
                end,cap,_ = O.advance(a,np.array(pt['actions'][cursor]))
                assert not end and not cap
                cursor += 1
            rows.append(fn(a,env,m,pt,c))
        return rows


def path(i):
    return ROOT/f'point-{i:02}.json'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    L.compiled()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = G.motor('combined')
    for i,b in enumerate(p['jobs']):
        if i%3!=slot:
            continue
        f = path(i)
        if not f.exists():
            t = process_time()
            rows = replay(a,b,m,validate)
            _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-t))
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        print(i,[(v['c']['paid'],v['anchor'],v['extra']) for v in z['rows']],flush=True)


def report():
    data,extra,files,cpu = [],[],[],0.
    for i,b in enumerate(_read(PLAN)['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN) and [r['c'] for r in z['rows']]==b['cases']
        files.append(_hash(path(i)))
        cpu += z['cpu']
        for r in z['rows']:
            data.append([int(r['c']['paid']),r['anchor']])
            extra.extend(r['extra'])
    assert len(data)==29 and len(extra)==39
    n = sum(x==y for x,y in data)
    k = sum(x==y for x,y in extra)
    a = np.array(extra).reshape(-1,3,2).sum(0)
    ok = n>=28 and k>=37 and a[1,1]>a[0,1]
    print(n,k,a,cpu,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,original=n,
                                  tapes=k,control=a.tolist(),advance=bool(ok)))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
