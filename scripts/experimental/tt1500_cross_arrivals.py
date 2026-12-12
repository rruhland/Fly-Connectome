"""Ask whether passing a motor perturbation test predicts success on different shots."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1478_motion_stability as J
from .tt4_transfer_trial import _read,_write,_hash
ROOT = Path('artifacts/tt1500_cross_arrivals')
PLAN = ROOT/'protocol.json'
LIB = ROOT/'targets.npz'
R,A,C,P,D = J.R,J.A,J.C,J.P,J.D


def library():
    rows = _read(R.B.ROOT/'summary.json')['rows']
    center = _read(A.PLAN)['center']
    offers = _read(J.ROOT/'summary.json')['rows']
    paths,meta = [],[]
    for i,(r,v) in enumerate(zip(rows,offers,strict=True)):
        if r['paid']:
            continue
        z = _read(R.ROOT/f'case-{i:02}.json.gz')
        assert z['prefix']==v['prefix']==r['prefix']
        seen = {}
        for j,q in enumerate(z['roles']):
            if not q['round']:
                continue
            path = A.fold(q['path'],1 if r['family']=='left' else -1,center)
            k = path.tobytes()
            kept = v['retained'][j+1]
            if k in seen:
                d = meta[seen[k]]
                assert d['retained']==kept
                d['roles'].append(j)
                continue
            seen[k] = len(paths)
            meta.append(dict(source=i,roles=[j],retained=kept,loss=q['loss'],round=q['round']))
            paths.append(path)
    return np.array(paths),meta,rows


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    paths,demos,rows = library()
    np.savez_compressed(LIB,paths=paths)
    files = [Path(__file__),LIB,A.PLAN,R.B.ROOT/'summary.json',C.PLAN,C.DATA]
    files += [Path(m.__file__) for m in (J,R,A,C,D,P.E)]
    files += [R.PLAN,J.PLAN,J.ROOT/'summary.json',R.ROOT/'summary.json',*R.ROOT.glob('case-*.json.gz')]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        demos=demos,method='Score every distinct TT1476 recovery path on every TT1473 '
        'early cut using its target history reflected about the optical arm center. '
        'No lookahead or teacher at inference. Verify reproduction on all source '
        'arrivals. Measure transfer only after excluding matching launch ID and physical '
        'release. Primary contrast compares two recoveries of the SAME source shot, '
        'one stable on >=10 of 12 TT1478 checks and one below threshold. For each '
        'such source, average across variants in the group and test on the same '
        'eight nearest distinct other launch IDs by TT1453 key. Report all eligible '
        'and one-nearest-context player with and without filtering separate from '
        'teacher headroom. No selection by evaluation outcomes.',
        gate='Require >=6 matched sources and at least 5 percentage points higher '
        'average transfer to endorse stability screening. Otherwise stop using '
        'these motor perturbations as a proxy for cross-arrival transfer.'))
    print(len(paths),len(rows),flush=True)


def exclude(x,y):
    return x['launch']==y['launch'] or x['release']==y['release']


def neighbors(i,rows):
    x = np.array([r['feature'] for r in rows])
    order = np.argsort(np.sum((x-x[i])**2,axis=1),kind='stable')
    return [int(j) for j in order if not exclude(rows[j],rows[i])]


def stats(demos,rows,paid):
    y = np.array(paid)
    stable = np.array([d['retained']>=10 for d in demos])
    src = np.array([d['source'] for d in demos])
    assert y[src,np.arange(len(demos))].all()
    paired = []
    for i in sorted(set(src.tolist())):
        if not all((stable[src==i]==v).any() for v in [False,True]):
            continue
        a = neighbors(i,rows)
        b = list({rows[j]['launch']:j for j in reversed(a)}.values())
        near = [j for j in a if j in b][:8]
        def comparison(ids):
            return [float(y[ids][:,(src==i)&(stable==v)].mean()) for v in [False,True]]
        paired.append(dict(i=i,near=near,rates=comparison(near),all=comparison(a)))
    direct = []
    for i,r in enumerate(rows):
        order = neighbors(i,rows)
        def choices(filtered):
            return [k for j in order for k in np.flatnonzero(src==j).tolist() if not filtered or stable[k]]
        u,v = choices(False),choices(True)
        direct.append([r['paid'],y[i,u[0]],y[i,v[0]],r['paid'] or y[i,u].any(),r['paid'] or y[i,v].any()])
    z = np.array(direct)
    near,all_rates = [np.mean([r[k] for r in paired],axis=0).tolist() if paired else [0.,0.]
                      for k in ['rates','all']]
    return dict(paired=paired,near=near,all_rates=all_rates,stable=int(stable.sum()),
            legal=z.sum(0).tolist(),lost=(~z&z[:,:1]).sum(0).tolist(),saved=(z&~z[:,:1]).sum(0).tolist(),
            passed=len(paired)>=6 and near[1]>=near[0]+.05)


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for src in (p,_read(C.PLAN)) for f,h in src['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows = _read(R.B.ROOT/'summary.json')['rows']
    center = _read(A.PLAN)['center']
    with np.load(LIB) as f:
        paths = f['paths']
    start = process_time()
    paid,hits = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(C.load(m)):
            t = w['ticks'][0]
            assert r['prefix']==rows[i]['prefix'] and (A.side(t['x'])==1)==(r['family']=='left')
            u = A.drive(t,A.fold(paths,A.side(t['x']),center),m.limits)
            z = D.score(a,sim,c,latch,u)
            paid.append(z['legal'].tolist())
            hits.append((z['approach'][:,18]>0).tolist())
            if i%12==0:
                print(i,round(process_time()-start,1),flush=True)
    out = stats(p['demos'],rows,paid)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),legal=paid,hits=hits,stats=out,cpu=process_time()-start))
    print(len(out['paired']),{k:v for k,v in out.items() if k!='paired'})


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
