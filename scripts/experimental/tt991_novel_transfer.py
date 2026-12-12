"""Transfer the nine actual +6 teaching repairs on different mixed launches."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt990_novel_teaching as H,tt951_full_window_coach as C
from .tt4_transfer_trial import _read,_write,_hash

U,S,A = H.B.U,H.S,C.A
ROOT = Path('artifacts/tt991_novel_transfer')
PLAN = ROOT/'protocol.json'


def project(w):
    return U.H.view(w['ticks'][6]['x'])/U.R.SCALE[:6]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    s = _read(H.ROOT/'summary.json')
    assert s['advance']
    files = [Path(__file__),H.PLAN,H.ROOT/'summary.json',C.PLAN,Path(C.__file__)]
    lessons,anchors,seen = [],[],set()
    for i,h in enumerate(s['files']):
        f = H.path(i)
        assert _hash(f)==h
        files.append(f)
        z = _read(f)
        if not z['case']['paid'] and z['replay']['legal']:
            lessons.append(str(f))
        seen.add(z['case']['id'])
    cases = _read(H.B.PLAN)['cases']
    jobs = []
    for i,src in enumerate(cases[72:]):
        for j,pt in enumerate(_read(Path(src))['points']):
            todo = []
            for k,w in enumerate(pt['windows']):
                key = project(w)
                paid = pt['credit'][k]['legal']
                if i<24:
                    seen.add(pt['card']['id'])
                    if paid:
                        anchors.append(key.tolist())
                else:
                    assert pt['card']['id'] not in seen
                    todo.append(dict(k=k,key=key.tolist(),paid=paid))
            if i>=24 and todo:
                jobs.append(dict(f=src,j=j,cases=todo))
    from scipy.spatial import cKDTree
    d = _read(H.B.ROOT/'observations.json.gz')
    tree = cKDTree([r['6'][:6] for r in d['base']])
    for b in jobs:
        b['cases'] = [c for c in b['cases'] if tree.query(c['key'],k=5)[0][-1]>p['cutoff']]
    jobs = [b for b in jobs if b['cases']]
    assert len(lessons)==9 and sum(len(b['cases']) for b in jobs)==53
    p['pins'].update(_read(C.PLAN)['pins'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],jobs=jobs,lessons=lessons,anchors=anchors,
        method='All 53 TT969 prior unusual +6 approaches. No TT957 '
        'launch ids. Transfer the nine TT990 successful rescues '
        'by whole feedback drives, by the paired difference in '
        'feedback drives on that source, and by a time-aligned '
        'difference using the optical estimate at +6. For each '
        'report capacity, closest optical repair and a conservative '
        'readout changing only when a rescue is closer than any '
        'TT957 win. The recorded reference drive is an offline '
        'rehearsal anchor, not a live policy. Use only actions '
        'and camera and encoder observations to construct lessons.',
        decision='Require >=50/53 agreements. For live play seek '
        'at least four net gains with <=2 losses. For learning '
        'from practice transfers, seek >=10 of the 23 failures '
        'reachable with one representation. Otherwise change the '
        'movement space, do not adjust neighbor thresholds.'))


def drive(m,h,j,tape):
    d = np.zeros((32,5))
    for i,(u,v) in enumerate(zip(tape[:32],h[j:])):
        d[i] = u[:5]+m.actor.gain@U.Body.body(v['q'],h[j+i-1]['q'],v['ref'])
    return d


def original(m,pt,k):
    w = pt['windows'][k]
    h = w['ticks']
    d = drive(m,h,6,pt['actions'][w['t']+6:])
    return d,(m.actor.gain,np.array(h[6]['q']),np.array(h[5]['q']),np.array(h[6]['ref']),m.limits[0])


def bank(m,p):
    rows = []
    for name in p['lessons']:
        z = _read(Path(name))
        c = z['case']
        pt = _read(Path(c['origin']))['points'][c['point']]
        d = drive(m,z['history'],14,z['tape'])
        old,_ = original(m,pt,c['leg'])
        n = min(32,len(z['tape']),len(pt['windows'][c['leg']]['ticks'])-6)
        change = d-old
        change[n:] = 0.
        rows.append((c['key'],d,change))
    return tuple(np.array(a) for a in zip(*rows))


def align(diff,offset):
    j = np.arange(len(diff))
    return np.stack([np.interp(j+offset,j,v,left=0,right=0) for v in diff.T],1)


def path(i):
    return ROOT/f'point-{i:02}.json'


def trial(a,m,b,library,anchors):
    pt = _read(Path(b['f']))['points'][b['j']]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
    keys,ds,delta = library
    rows = []
    t = 0
    for c in b['cases']:
        k = c['k']
        w = pt['windows'][k]
        while t<w['t']+6:
            end,cap,_ = A.O.advance(a,np.asarray(pt['actions'][t]))
            assert not end and not cap
            t += 1
        key = project(w)
        assert key.tolist()==c['key']
        base,args = original(m,pt,k)
        assert np.array_equal(a.joints,args[1])
        shifted = np.array([align(d,(x[0]-key[0])*U.R.SCALE[0]) for d,x in zip(delta,keys)])
        drives = np.concatenate([base[None],ds,base+delta,base+shifted])
        y = C.teacher(env,drives,args)[0]
        dist = np.linalg.norm(keys-key,axis=1)
        rows.append(dict(paid=c['paid'],prior=bool(y[0]),near=int(dist.argmin()),
            use=bool(dist.min()<np.min(np.linalg.norm(anchors-key,axis=1))),
            offers=y[1:].reshape(3,-1).tolist()))
    return rows


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = U.Y.motor('early')
    library = bank(m,p)
    for i,b in enumerate(p['jobs']):
        if i%3!=slot or path(i).exists():
            continue
        start = process_time()
        with U.Y.course(a),S.C.NEAR.local.partner.enabled([]):
            rows = trial(a,m,b,library,np.array(p['anchors']))
        _write(path(i),dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))
        print(i,len(rows),flush=True)


def report():
    rows,files,cpu = [],[],0.
    for i,b in enumerate(_read(PLAN)['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN)
        files.append(_hash(path(i)))
        rows.extend(z['rows'])
        cpu += z['cpu']
    y = np.array([r['offers'] for r in rows])
    near = np.array([v[:,r['near']] for r,v in zip(rows,y)])
    prior = np.array([r['prior'] for r in rows])
    paid = np.array([r['paid'] for r in rows])
    use = np.array([r['use'] for r in rows])
    def score(z):
        return dict(saved=z[~paid].sum(0).tolist(),lost=(~z[paid]).sum(0).tolist())
    s = dict(n=len(y),wins=int(paid.sum()),agreement=int((paid==prior).sum()),
        ceiling=score(y.any(2)),nearest=score(near),protected=score(np.where(use[:,None],near,prior[:,None])),
        changes=int(use.sum()))
    print(s,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,stats=s))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
