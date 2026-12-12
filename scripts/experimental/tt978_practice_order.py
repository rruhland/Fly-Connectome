"""Prioritize new practice interventions using the failures left by earlier ones."""
from pathlib import Path
from math import comb
from time import process_time
import sys
import numpy as np
from . import tt956_motion_planes as T,tt976_phase_learning as U
from .tt4_transfer_trial import _read,_write,_hash

V,A,S,B = T.V,T.A,T.S,U.B
ROOT = Path('artifacts/tt978_practice_order')
PLAN = ROOT/'protocol.json'


def sequence(rows,kind='both'):
    y = np.array([r['previous']+r['random'] for r in rows])
    win = np.array([r['prior'] for r in rows],bool)
    alive = ~win
    order = []
    # Penalize spoiling prior wins, then keep those mistakes that are
    # still unsolved. Ignore already solved errors on subsequent rounds.
    keep = y[win].mean(0)
    for _ in range(4):
        score = np.zeros(y.shape[1])
        if kind!='wins':
            score += y[alive].sum(0)/max(1,alive.sum())
        if kind!='faults':
            score += keep
        score[order] = -1.
        idx = int(np.argmax(score))
        order.append(idx)
        alive &= y[:,idx]==0
    return order


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    files = [Path(__file__),Path(T.__file__),Path(V.__file__),T.PLAN,T.ROOT/'summary.json']
    train,seen = [],set()
    for i,b in enumerate(p['jobs']):
        f = T.path(i)
        assert _hash(f)==_read(T.ROOT/'summary.json')['files'][i]
        files.append(f)
        train.extend(_read(f)['rows'])
        seen.add(A.episode(b['job'])['card']['id'])
    for item in _read(V.PLAN)['lessons']:
        seen.add(A.episode(_read(T.Q.PLAN)['cases'][item['i']]['job'])['card']['id'])
    jobs = []
    used = set()
    for tag,src,name in [('combined',U.G,'combined'),('early',U.Y,'early'),
                          ('practice',B.F,'early'),('mixed',B,'prior')]:
        z = _read(src.PLAN)
        p['pins'].update(z['pins'])
        files.extend([src.PLAN,src.ROOT/f'{name}.json'])
        for i,h in zip(z['indices'],_read(src.ROOT/f'{name}.json')['files'],strict=True):
            f = src.ROOT/f'{name}-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            for j,pt in enumerate(_read(f)['points']):
                ident = pt['card']['id']
                if ident in seen or ident in used:
                    continue
                cases = []
                for k,w in enumerate(pt['windows']):
                    cue = V.cue(w)
                    if cue:
                        n,x = cue
                        cases.append(dict(k=k,lead=n,key=x.tolist(),paid=pt['credit'][k]['legal']))
                if cases:
                    used.add(ident)
                    jobs.append(dict(job=dict(tag=tag,f=str(f),i=i,j=j),cases=cases))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    orders = {k:sequence(train,k) for k in ('both','wins','faults')}
    print(orders,len(jobs),sum(len(b['cases']) for b in jobs))
    p.update(jobs=jobs,orders=orders,
        method='TT956 observed 16 action interventions on 43 approaches. '
        'Learn which four changes to try and in what order on a failed '
        'approach. Greedily maximize fraction of still unresolved faults '
        'fixed plus fraction of old successes retained. Compare using '
        'only wins or only faults and the exact expectation of drawing '
        'uniformly without replacement from all 16 actions. Test once on '
        'all disjoint public TT954 right cues from the mixed courses '
        'TT919/934/957/969. We know prior game results and TT958 tested '
        'a single edit live on TT957. We have no intervention matrix on '
        'this cohort. Score first payment cost capped at 5 and successes '
        'within four attempts. Report retention if the first action were '
        'applied to the control wins. Collect all 16 for matched controls. '
        'Historical physical practice from prior feedback drives only.',
        gate='Require >=95% reference agreement. For faster practice '
        'require at least two additional solutions vs random expectation '
        'and >=15% lower cost, with nonnegative gains on TT969. '
        'For direct first use require >=3 net gains and at most one '
        'lost old win. No tuning on this evaluation.')
    _write(PLAN,p)


def path(i):
    return ROOT/f'point-{i:02}.json'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    T.C.compiled()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    for i,b in enumerate(p['jobs']):
        if i%3!=slot or path(i).exists():
            continue
        t = process_time()
        with U.Y.course(a),S.C.NEAR.local.partner.enabled([]),A.patch.object(T,'key',V.key,create=True):
            rows = T.point(a,m,b,p['axes'])
        _write(path(i),dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-t))
        print(i,len(rows),flush=True)


def stats(rows,orders):
    win = np.array([r['c']['paid'] for r in rows])
    y = np.array([r['previous']+r['random'] for r in rows])
    s = dict(n=len(rows),wins=int(sum(win)),agree=sum(r['prior']==r['c']['paid'] for r in rows))
    for group,indices in [('cold',range(16)),('random_plane',range(8,16)),('prior_plane',range(8))]:
        z = y[:,indices]
        n = z.shape[1]
        q = np.array([[comb(n-int(k),j)/comb(n,j) for j in range(5)] for k in z[~win].sum(1)])
        s[group] = dict(cost=float(q.sum()),solved=float(sum(1-q[:,4])),
                        retained=float(z[win].sum()/n),first=float(z[~win].sum()/n))
    for name,order in orders.items():
        v = y[~win][:,order]
        s[name] = dict(cost=int(len(v)+np.cumprod(1-v,1).sum()),solved=int(v.any(1).sum()),
                     retained=int(y[win,order[0]].sum()),first=int(v[:,0].sum()))
    return s


def report():
    p = _read(PLAN)
    files,cpu,rows,later = [],0.,[],[]
    for i,b in enumerate(p['jobs']):
        r = _read(path(i))
        assert r['protocol']==_hash(PLAN)
        files.append(_hash(path(i)))
        cpu += r['cpu']
        rows.extend(r['rows'])
        if b['job']['tag']=='mixed':
            later.extend(r['rows'])
    s,t = [stats(v,p['orders']) for v in (rows,later)]
    ok = s['agree']>=.95*s['n']
    a,b = s['both'],s['cold']
    faster = ok and a['solved']>=b['solved']+2 and a['cost']<=.85*b['cost'] and t['both']['solved']>=t['cold']['solved']
    direct = ok and a['first']+a['retained']>=s['wins']+3 and a['retained']>=s['wins']-1
    print(s,t,faster,direct,cpu)
    _write(ROOT/'summary.json',dict(files=files,cpu=cpu,protocol=_hash(PLAN),all=s,later=t,
                                      faster=faster,direct=direct))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
