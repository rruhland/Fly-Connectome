"""Whole-stroke acquisition and cross-launch reuse on the hard right misses."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt949_population_learning as W
from .tt4_transfer_trial import _read,_write,_hash

B,A,L,S = W.B,W.A,W.A.L,W.S
ROOT = Path('artifacts/tt950_whole_stroke')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(W.PLAN)
    f = W.ROOT/'fit.json.gz'
    z = _read(f)
    assert not z['advance']
    files = [Path(__file__),Path(W.__file__),W.PLAN,f]
    p['pins'].update({str(q.resolve().relative_to(Path.cwd())):_hash(q) for q in files})
    hard = np.flatnonzero(~np.hstack([h['paid'] for h in z['history']]).any(1)).tolist()
    assert len(hard)==9
    p.update(hard=hard,seed=950121226,
        method='Same 29 TT949 training approaches, this time from first '
        'incoming cue. Baseline replay with reconstructed 20-tick '
        'feedback drive. Compare direct TT848 onset-only prediction, '
        'every successful other-launch feedback sequence, and linear '
        'halfway mixtures with the onset prediction. Compare also 24 '
        'opposing smooth changes around each direct onset drive per '
        'approach, three time coefficients per joint. Binary reward '
        'from isolated TT948, no future inputs in direct proposals. '
        'Do not use the actual per-shot reconstructed anchor as a '
        'proposal. No heuristic based on which trials will be legal. '
        'Upper bounds on training availability only.',
        gate='Require >=28/29 baseline label agreement and >=6 of the '
        'nine previously unsolved shots to have a legal movement '
        'among the cross-launch candidates or perturbations before '
        'learning a reusable controller from these proposals. No '
        'evaluation data or qualification credit.')
    _write(PLAN,p)


def inputs(m,pt,k):
    w = pt['windows'][k]
    q,prev,ref = map(np.array,(w['ticks'][0]['q'],w['pre'][-1]['q'],w['ticks'][0]['ref']))
    d = np.zeros((20,5))
    last = prev
    for j,v in enumerate(w['ticks'][:20]):
        body = L.D.F.B.body(v['q'],last,v['ref'])
        d[j] = np.asarray(pt['actions'][w['t']+j][:5])+m.actor.gain@body
        last = v['q']
    return d,(m.actor.gain,q,prev,ref,m.limits[0])


def roster(m,p):
    rows = []
    for b in p['jobs']:
        pt = A.episode(b['job'])
        for c in b['cases']:
            rows.append(dict(i=len(rows),id=pt['card']['id'],paid=c['paid'],
                 k=c['k'],drive=inputs(m,pt,c['k'])[0]))
    return rows


def replay(a,b,m,fn):
    job = b['job']
    pt = A.episode(job)
    family = A.R.family if job['tag']=='trio' else A.G.Z.family
    with A.G.context(a),A.patch.object(A.P,'family',family),S.C.NEAR.local.partner.enabled([]):
        a.launch(pt['shot'],card=pt['card'])
        a.partner.reset(seed=pt['card']['seed'])
        env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=L.F.native.Rollout(a,1)))
        cursor = 0
        rows = []
        for c in b['cases']:
            limit = pt['windows'][c['k']]['t']
            while cursor<limit:
                end,cap,_ = A.O.advance(a,np.array(pt['actions'][cursor]))
                assert not end and not cap
                cursor += 1
            rows.append(fn(a,env,m,pt,c))
        return rows


def candidates(m,pt,k,pool,seed):
    w = pt['windows'][k]
    src = next(r for r in pool if (r['id'],r['k'])==(pt['card']['id'],k))
    m.policy.active = False
    u = m.policy.read(0,w['ticks'][0]['x'])[0]
    donors = [r for r in pool if r['paid'] and r['id']!=src['id']]
    other = np.stack([r['drive'] for r in donors])
    basis = np.cos(np.outer((np.arange(20)+.5)*np.pi/20,np.arange(3)))
    noise = np.random.default_rng(seed+src['i']).normal(size=(12,3,5))*.14
    noise = basis@noise
    assert u.shape==(20,5) and other.shape[1:]==u.shape
    return src['i'],[r['i'] for r in donors],np.concatenate([u[None],other,(other+u)*.5,u+noise,u-noise])


def path(i):
    return ROOT/f'point-{i:02}.json'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with B.context():
        L.compiled()
        S.C.worker([slot])
        a = S.M.WORLD[0][0]
        a.max_steps = 1000000
        m = A.G.motor('combined')
        pool = roster(m,p)
        def trial(a,env,m,pt,c):
            k = c['k']
            d,args = inputs(m,pt,k)
            assert np.array_equal(a.joints,args[1])
            idx,ids,z = candidates(m,pt,k,pool,p['seed'])
            y = A.rewards(env,np.concatenate([d[None],z]),args)
            n = len(ids)
            return dict(idx=idx,ids=ids,paid=c['paid'],anchor=int(y[0]),direct=int(y[1]),
                reuse=y[2:2+n].tolist(),mix=y[2+n:2+2*n].tolist(),noise=y[2+2*n:].tolist())
        for i,b in enumerate(p['jobs']):
            if i%3!=slot:
                continue
            f = path(i)
            if not f.exists():
                t = process_time()
                rows = replay(a,b,m,trial)
                _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-t))
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            print(i,[(r['idx'],r['anchor'],r['direct'],sum(r['reuse']),sum(r['mix']),sum(r['noise'])) for r in z['rows']],flush=True)


def report():
    p = _read(PLAN)
    rows,files,cpu = [],[],0.
    for i,b in enumerate(p['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN)
        files.append(_hash(path(i)))
        cpu += z['cpu']
        rows.extend(z['rows'])
    assert [r['idx'] for r in rows]==list(range(29))
    n = sum(r['paid']==r['anchor'] for r in rows)
    def stats(rr):
        totals = {k:sum(any(r[k]) for r in rr) for k in ('reuse','mix','noise')}
        return dict(n=len(rr),**totals,direct=sum(r['direct'] for r in rr),
            available=sum(any(r['mix']+r['noise']+r['reuse']) for r in rr))
    hard = stats([rows[i] for i in p['hard']])
    ok = hard['available']>=6 and n>=28
    g = dict(all=stats(rows),hard=hard,wins=stats([r for r in rows if r['paid']]))
    print(n,g,ok,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),agreement=n,files=files,stats=g,cpu=cpu,advance=ok))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
