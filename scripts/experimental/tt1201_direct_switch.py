"""Can TT1200 lessons transfer across launch IDs in the deployed slow policy?"""
from copy import copy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tt1200_switch_coach as C,tt906_high_insertion as A
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1201_direct_switch')
PLAN = ROOT/'protocol.json'
N,H,D = C.N,C.H,A.D


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(C.PLAN)
    s = _read(C.ROOT/'summary.json')
    assert s['protocol']==_hash(C.PLAN)
    assert sum(r['after']-r['before'] for r in s['rows'])>=2
    files = [Path(__file__),Path(A.__file__),Path(C.__file__),C.PLAN,C.ROOT/'summary.json']
    for i,r in enumerate(s['rows']):
        f = C.ROOT/f'case-{i:02}.json.gz'
        assert r['digest']==_hash(f)
        files.append(f)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='TT1187 actual slow approaches. Preserve each native '
        'prefix through tick nine. Compare the direct controller with '
        'the same motor plus all successful TT1200 teacher samples on '
        'other launch IDs, omitting every sample on the current launch. '
        'TT906 conversion to encoder-adjusted actions, offsets zero '
        'through ten or earlier loss of descending-table-direction sight. '
        'Use the same ten-tick finish and existing actuator correction. '
        'Compare signed commands and public prefix, actual flight, '
        'native events and outcome. No online test examples appended.',
        gate='Require at least two net additional legal returns with no '
        'more than one regression. Then test a separate unseen roster.')
    _write(PLAN,p)


def lessons(m):
    for i,r in enumerate(_read(C.ROOT/'summary.json')['rows']):
        if not r['after']:
            continue
        h = _read(C.ROOT/f'case-{i:02}.json.gz')['history']
        x,d = [],[]
        for j in range(20):
            v,u = h[14+j:16+j]
            rate = (np.array(u['ref'])-v['ref'])[:5]/m.limits[0][:5]
            body = D.F.B.body(v['q'],h[13+j]['q'],v['ref'])
            d.append(rate+body@m.actor.gain.T)
            if j<=10 and len(x)==j and v['x'] and v['x'][4]<-.85:
                x.append(v['x'])
        if x:
            yield r['id'],D.Q.project(x)/D.Q.SCALE,np.stack([d[j:j+10] for j in range(len(x))])


def augment(base,examples,excluded):
    ids,x,y = zip(*(v for v in examples if v[0]!=excluded))
    m = copy(base)
    m.field = D.F.D.E.T.J.Prior(np.vstack([base.field.x,*x]),
                                np.vstack([base.field.y,np.vstack(y).reshape(-1,50)]))
    return m,list(ids)


def run(role,slot):
    p = _read(PLAN)
    assert role in ('base','added') and all(_hash(Path(f))==h for f,h in p['pins'].items())
    H.S.C.worker([int(slot)])
    a = H.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = N.T.motor('prior')
    examples = list(lessons(m))
    for i,r in enumerate(C.material()):
        c = r['case']
        assert c==p['cases'][i]
        f = ROOT/f'{role}-{i:02}.json.gz'
        pt = _read(Path(c['origin']))['points'][c['point']]
        e = pt['credit'][c['leg']]['eligibility']
        model = m.early if e.get('early') else m.extra if H.high(r['history'][-1]['x']) else m
        ids = []
        if role=='added':
            model,ids = augment(model,examples,c['id'])
        assert c['id'] not in ids
        def old_point(path):
            return {'point':pt} if str(path)==c['origin'] else _read(path)
        if not f.exists():
            with (H.S.C.NEAR.local.partner.enabled([]),H.P.broadened(a),
                  patch.object(H.S.M.C.core,'draw',H.P.draw),N.S.enabled(a),
                  patch.object(A,'_read',old_point),patch.object(H,'high',lambda x:x[4]<-.85)):
                z = A.trial(model,r)
            _write(f,dict(protocol=_hash(PLAN),i=i,role=role,ids=ids,**z))
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['ids']==ids
        if role=='base':
            start = r['onset']+10
            assert z['replay']['legal']==c['paid'] and z['release']==e['release']
            assert z['tape']==pt['actions'][start:start+len(z['tape'])]
        print(i,c['paid'],z['replay']['legal'],z['release'],flush=True)


def report():
    p = _read(PLAN)
    rows = []
    for i,c in enumerate(p['cases']):
        a,b = [ROOT/f'{role}-{i:02}.json.gz' for role in ('base','added')]
        x,y = _read(a),_read(b)
        assert x['replay']['legal']==c['paid'] and c['id'] not in y['ids']
        rows.append(dict(i=i,before=c['paid'],after=y['replay']['legal'],changed=x['tape']!=y['tape'],
                         base=_hash(a),added=_hash(b)))
    print(sum(r['before'] for r in rows),sum(r['after'] for r in rows))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
