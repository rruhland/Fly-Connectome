"""Test an additive two-dimensional practice space on disjoint launches."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt954_early_transfer as V
from .tt4_transfer_trial import _read,_write,_hash

Q,A,S,O,C = V.Q,V.A,V.S,V.O,V.C
ROOT = Path('artifacts/tt956_motion_planes')
PLAN = ROOT/'protocol.json'


def probes(axes):
    angle = np.pi*np.arange(4)/4
    ring = np.stack([np.cos(angle),np.sin(angle)],1)@axes
    z = .7*np.stack([ring,-ring],1).reshape(8,3,5)
    basis = np.zeros((32,3))
    basis[:20] = np.cos(np.outer((np.arange(20)+.5)*np.pi/20,np.arange(3)))
    return basis@z


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(V.PLAN)
    coeff = []
    files = [Path(__file__),V.PLAN,V.ROOT/'summary.json']
    for c in p.pop('lessons'):
        f = Q.path(c['i'])
        files.append(f)
        r = _read(f)['rows']['early']
        coeff.append(Q.diversity(r['lesson'])[r['index']])
    _,sv,axes = np.linalg.svd(coeff,full_matrices=False)
    random = np.linalg.qr(np.random.default_rng(956).normal(size=(15,2)))[0].T
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(singular=sv.tolist(),axes=dict(previous=axes[:2].tolist(),random=random.tolist()),
        method='TT954 historical practice, same 43 cues and labels. '
        'Apply eight mirrored equal radius .70 changes in two dominant '
        'directions from the eight TT953 verified edits, or eight on a '
        'random orthonormal plane. Both additive to the original recorded '
        'feedback drive, not replacements. Control responses by encoder '
        'only, no future measurements as features for the learner. '
        'Binary practice ceiling, never a deployed policy.',
        gate='Require >=41/43 agreements and >=4/9 stronger faults '
        'accessible within eight probes for a useful action space. '
        'To justify reuse need >=2 extra saves pooled vs random and '
        'no fewer on stronger. Otherwise abandon the plane.')
    _write(PLAN,p)


def point(a,m,b,lessons):
    pt = A.episode(b['job'])
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
    t = 0
    rows = []
    for c in b['cases']:
        k,n = c['k'],c['lead']
        w = pt['windows'][k]
        while t<w['t']-n:
            end,cap,_ = O.advance(a,np.array(pt['actions'][t]))
            assert not end and not cap
            t += 1
        x = key(*w['pre'][-n-1:][:2])
        assert x.tolist()==c['key']
        prior,args = Q.block(m,pt,k,n)
        assert np.array_equal(a.joints,args[1])
        drives = np.concatenate([prior[None]]+[prior+probes(v) for v in lessons.values()])
        y = C.teacher(env,drives,args)[0].astype(int).tolist()
        rows.append(dict(c=c,prior=y[0],previous=y[1:9],random=y[9:]))
    return rows


def path(i):
    return ROOT/f'point-{i:02}.json'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    for i,b in enumerate(p['jobs']):
        if i%3!=slot:
            continue
        f = path(i)
        if not f.exists():
            t = process_time()
            with A.G.context(a),A.patch.object(A.P,'family',A.R.family),S.C.NEAR.local.partner.enabled([]):
                rows = point(a,m,b,p['axes'])
            _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-t))
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        print(i,stats(z['rows']),flush=True)


def stats(rows):
    failed = [r for r in rows if not r['prior']]
    s = dict(n=len(rows),agree=sum(r['prior']==r['c']['paid'] for r in rows),faults=len(failed))
    for key in ('previous','random'):
        s[key] = dict(saves=sum(any(r[key]) for r in failed),
            cost=sum((r[key]+[1]).index(1)+1 for r in failed),
            retain=sum(sum(r[key]) for r in rows if r['prior']))
    return s


def report():
    groups,files,cpu = {},[],0.
    p = _read(PLAN)
    for i,b in enumerate(p['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN) and [r['c'] for r in z['rows']]==b['cases']
        groups.setdefault(b['job']['tag'],[]).extend(z['rows'])
        files.append(_hash(path(i)))
        cpu += z['cpu']
    pooled = stats(sum(groups.values(),[]))
    groups = {k:stats(v) for k,v in groups.items()}
    valid = pooled['agree']>=41
    strong, = [s for s in groups.values() if s['faults']==9]
    ok = [k for k in ('previous','random') if valid and strong[k]['saves']>=4]
    reuse = 'previous' in ok and pooled['previous']['saves']>=2+pooled['random']['saves'] and (
        strong['previous']['saves']>=strong['random']['saves'])
    print(pooled,groups,cpu,ok,reuse)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,
           stats=pooled,groups=groups,advance=ok,reuse=reuse))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
