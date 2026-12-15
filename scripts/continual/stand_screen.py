"""CL214. Offline reach audit in both coordinate frames, never a game filter."""
from collections import Counter
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys

from . import delivery_audit as audit
from .delivery_audit import _read, _write, digest
from .repeat_contact import stand


ROOT = Path('artifacts/cl214_stand_screen')


def translate(path,delta):
    copy = path.copy()
    copy[:,1:4] -= delta
    return copy


def group(rows):
    def counts(r):
        return [len(r)]+[sum(x[k] for x in r) for k in ('paid','touch','contact','possible','stable')]
    return {key:counts([r for r in rows if (r['shifted']!='none')==ok])
            for key,ok in [('pass',True),('miss',False)]}


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1180_switch_partner as sw
    from scripts.experimental import tt29_partner_fast as fast,tt29_rally_physics as physics
    start = process_time()
    src = audit.ROOT/'results.json'
    ref = _read(src)
    assert all(digest(k)==h for k,h in ref['pins'].items())
    files = {ROOT/'PROTOCOL.md',Path(__file__),src,sw.reach.ATLAS,sw.cells.ROUTES,sw.cells.stock.ROUTE_INDEX,
             *sw.cells.OFFER_SOURCES,Path(fast.__file__).with_suffix('.cpp')}
    files.update(Path(o.__file__) for o in (audit,t,sw,sw.reach,sw.cells,sw.cells.stock,stand,fast,physics))
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,_,_,_ = stand.setup(t)
    p = SimpleNamespace(atlas=sw.reach.load_atlas(),flight=fast.NativeBallFlight(a))
    seen = []
    for role,path,g in audit.entries(files):
        if role.endswith('_pair'):
            break
        for pt in g['points']:
            for k,d in enumerate(pt['placements']['delivered'][1:],1):
                s = audit.separation(pt,'rival_racket',d['far_contact'])
                raw = [s[j] for j in ('ball','velocity','spin')]
                world = p.flight._window(*raw,-1,False,.98,min_y=-1.86)
                extended = p.flight._window(*raw,-1,False,1.10,min_y=-1.99)
                prior = sw.certificate(p,world) or {}
                moved = sw.certificate(p,translate(extended,stand.DELTA)) or {}
                seen.append(dict(role=role,launch=pt['card']['id'],leg=k,world=prior.get('atlas','none'),
                                 sector=prior.get('sector'),shifted=moved.get('atlas','none')))
    a.close()
    for r,v in zip(seen,sum((ref['rows'][k] for k in ('prior','arc','pan')),[]),strict=True):
        assert (r['launch'],r['leg'])==(v['launch'],v['leg'])
        r['recorded'] = v['check']['atlas']
        for key in ('paid','touch','contact','possible','stable','index'):
            r[key] = v.get(key)
    summary = dict(mismatch=sum(r['world']!=r['recorded'] for r in seen),
                   shifted=dict(Counter(r['shifted'] for r in seen)),
                   paid=dict(Counter(r['shifted'] for r in seen if r['paid'])))
    for k in ('prior','arc'):
        data = [r for r in seen if r['role']==k]
        summary[k] = group(data)
        summary[k+'_sectors'] = {q:group([r for r in data if r['sector']==q])
                                 for q in ('left','right','forward_low')}
    print(summary)
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in sorted(files)}
    _write(ROOT/'results.json',dict(pins=pins,rows=seen,summary=summary,cpu=process_time()-start))


if __name__=='__main__':
    run()
