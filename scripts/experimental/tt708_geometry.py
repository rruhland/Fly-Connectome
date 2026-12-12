"""Descriptive exposure and errors by role. Native geometry only for retrospective diagnosis."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

from . import tt708_stroke_trust as M
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes


def describe(rows):
    def avg(k):
        v = [a[k] for a in rows if a[k] is not None]
        return float(np.mean(np.abs(v))) if v else None
    def band(k):
        v = [a[k] for a in rows if a[k] is not None]
        return np.quantile(v,[0,.1,.5,.9,1]).tolist() if v else None
    return dict(n=len(rows),legal=sum(r['legal'] for r in rows),contact=sum(r['touch'] for r in rows),
                errors=Counter(r['error'] for r in rows if not r['legal']),
                lanes=Counter(r['lane'] for r in rows),abs_landing_x=avg('landing'),
                abs_bounce_vx=avg('vx'),abs_receive_x=avg('x'),receive_x=band('x'),
                receive_z=band('z'),receive_speed=band('speed'),legal_landing_y=band('depth'))


def study(games):
    rows = []
    for s in games:
        count = 0
        for p in s['points']:
            outcomes = rally_outcomes(p['events'])
            placed = [d for d in p['placements']['delivered'] if d['near_bounce']]
            landed = [e['location'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1][1:]
            assert len(landed)==sum(e['legal'] for e in outcomes)
            for j,(e,d) in enumerate(zip(outcomes,placed,strict=True)):
                assert bool(d['near_landed'])==e['legal']
                line = d['receive_line']
                rows.append(dict(first=count==0,feed=j==0,exposure=p['card']['exposure'],legal=e['legal'],
                    touch=bool(d['near_contact']),error=None if e['legal'] else p['events'][-1]['reason'],
                    landing=landed[j][0] if e['legal'] else None,depth=landed[j][1] if e['legal'] else None,
                    vx=d['near_bounce']['velocity'][0],lane=d['observed_lane'],
                    x=line['xyz'][0] if line else None,z=line['xyz'][2] if line else None,
                    speed=float(np.linalg.norm(line['velocity'])) if line else None))
                count += e['legal']
        assert s['complete'] and count==s['returns']
    assert sum(r['first'] for r in rows)==len(games)
    groups = dict(all=rows,opening=[r for r in rows if r['first']],restart=[r for r in rows if r['feed'] and not r['first']],
                  following=[r for r in rows if not r['feed']])
    for g in ('compact','lateral'):
        groups[g] = [r for r in rows if r['exposure']==g]
        groups[g+'_follow'] = [r for r in groups[g] if not r['feed']]
    return {k:describe(v) for k,v in groups.items()}


def report(root,stock):
    path = root/'summary.json'
    results = _read(path)['results']
    out = {}
    for role,z in results.items():
        files = [stock(None,i,None) if role=='stock' else root/f'{role}-{i:02}.json.gz' for i in range(24)]
        assert [_hash(f) for f in files]==z['files']
        out[role] = a = study([_read(f) for f in files])
        assert a['all']['n']==z['offers'] and a['all']['legal']==z['total']
        print(role,[(k,v['legal'],v['n']) for k,v in a.items()],a['all'])
    _write(root/'geometry.json',dict(summary=_hash(path),script=_hash(Path(__file__)),results=out))


if __name__=='__main__':
    if sys.argv[1]=='708':
        report(M.ROOT,M.P.stock)
    else:
        from . import tt710_drive_replication as V
        assert sys.argv[1]=='710'
        report(V.ROOT,V.stock)
