"""CL1832. Independent chronology and movement check followed by paired analysis."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import return_speed_play as task, flight_narrow_score as earlier
from .return_speed_play import ROOT,ROLES,learn,old,base
from .flight_narrow_score import src,pair,player,review,checkup


def audit(r,weights,role):
    # Rebuild candidate marks from packet stamps and raw coordinates. A separate
    # pass verifies the exact narrow sequence including CL1649's single blank.
    evidence = task.replay(r,weights,role,True)
    broad = task.audit.measured_gap.Gap()
    strict = task.audit.measured_gap.Gap()
    active = False
    it = iter(r['detections'])
    candidates = deepcopy(r)
    lookup = {e['t']:e for e in evidence}
    seen = []
    for step in candidates['trace']:
        now = step['obs']['now']
        seq = step['obs']['samples']
        for j,s in enumerate(seq):
            d = next(it)
            t,w = d['gate']['stamp'],d['wrist']
            frame = dict(ball=d['ball'],face=d['face'],stamp=t)
            p = broad.position(frame,w,now,active)
            q = task.narrow.position(strict,frame,w,now,active)
            if t in lookup:
                assert active and q is None and s and s['t']==t+.5 and w and w['ball']
                assert d['face'] and now-w['stamp']<=.068 and now-t<=.068
                assert abs(t-w['stamp'])<=.052 and .65<d['ball'][2]/strict.lock[2]<1.45
                u,a = seen[-2:]
                assert t-u[0]==t-lookup[t]['source'] and a[1]
                y,z = strict.previous[1:]
                raw = (z-u[2])/(t-u[0])
                assert y==s['y'] and z==s['z'] and raw==lookup[t]['raw']
                lookup[t].update(i=step['i'],wide=None if not p else p['vz'])
                seq[j] = None
            seen.append((t,bool(d['ball'] and not task.audit.usable(d['ball'],strict.lock)),
                         strict.previous[2] if strict.previous else None))
        active = bool(step.get('choice'))
    # Check all unaffected packets, including the genuine gaps off this challenge.
    with patch.object(earlier.archived,'Vision',earlier.StrictVision):
        earlier.archived.validate(candidates,True)
    assert all('i' in v for v in evidence)
    return evidence


def one(i,row,files,constants,w,play,sim,banks):
    q, = pair.read(task.origin(i))
    files.append(task.origin(i))
    out = dict(i=i,seed=q['seed'],level=q['level'],strict=row['strict'],ordinary=row['ordinary'],
               diff={},proof={},recovery={},prior={})
    for role in ROLES:
        if role!='carry':
            banks[role] = learn.Estimator()
        weights = banks[role]
        out['prior'][role] = weights.n
        why = task.replay(q,deepcopy(weights),role,False)
        if why:
            j = i%24
            with task.config(role,i):
                r,proof,end,state = old.verify(j,'active',files)
                assert not proof['removed']
                p = old.mechanics(j,r,constants)
                events = audit(r,weights,role)
                assert events[0]['t']==why[0]['t'] and events[0]['velocity']==why[0]['velocity']
                # The observer above supersedes the ordinary validation on the
                # event frame. All other mechanical checks stay as before.
                def valid(a,allow):
                    assert a is r and allow
                    return events
                with patch.object(review.check,'validate',valid):
                    item = review.record(j,role,r,end)
                grade = checkup.check_motor(j,'active',r,p,state,w,play,sim)
                out[role] = base.compact(item,r,grade)
                out['proof'][role] = proof
                out['diff'][role] = earlier.compare(q,r)
                out['recovery'][role] = events
        else:
            assert not task.path(role,i).exists()
            assert audit(q,weights,role)==[]
            out[role] = out['strict']
    print(i,*[out[k]['n'] for k in ('strict',*ROLES)],flush=True)
    return out


def group(g):
    files = [*task.inputs(),Path(__file__),*[Path(m.__file__) for m in
             (review,pair,old,checkup,base.check,earlier,earlier.archived)]]
    constants = old.archive.sim.constants()
    w = np.array(json.loads(player.FIT.read_bytes())['w'])[None]
    records = pair.read(task.SOURCE)['rows']
    banks = {role:learn.Estimator() for role in ROLES}
    with pair.runtime() as (play,sim):
        rows = [one(i,records[i],files,constants,w,play,sim,banks) for i in range(6*g,6*g+6)]
    cost = sum(v['cpu'] for r in rows for v in r['proof'].values())
    base.write(ROOT/f'check-{g}.json.gz',dict(rows=rows,cpu=pair.cpu(),simulation=cost,pins=src.pins(files)))


def summarize(rows):
    methods = ('ordinary','strict',*ROLES)
    groups = dict(all=rows,first=rows[::6],second=rows[1::6],switched=rows[3::6],restore=rows[5::6],
                  repeat=[t for t in rows if t['i']%6 in (1,2,4)])
    stats = {k:{m:base.total(r,m) for m in methods} for k,r in groups.items()}
    diff = {m:{v:base.difference(rows,m,v) for v in methods} for m in ROLES}
    def passes(m,v):
        a,b = [stats['all'][k] for k in (m,v)]
        d = diff[m][v]
        return (d['omit_best']>0 and d['loss']==0 and a['floor']>=b['floor']
                and a['strong']>=b['strong'] and
                all(a[k]['rapid']<=b[k]['rapid'] for k in ('measured','issued')))
    counts = {}
    for m in ROLES:
        events = [e for r in rows for e in r['recovery'].get(m,[])]
        eligible = [e for e in events if e['wide'] is not None]
        def error(batch):
            return float(np.mean([abs(e['velocity']-e['wide']) for e in batch])) if batch else None
        counts[m] = dict(n=len(events),readable=len(eligible),mae=error(eligible),
                         down=error([e for e in eligible if e['wide']<0]),
                         reversed=sum(e['wide']>=0 for e in eligible),
                         changed=sum(r['diff'].get(m,{}).get('first') is not None for r in rows),
                         pass_strict=passes(m,'strict'))
    return dict(stats=stats,diff=diff,counts=counts,learned=all(passes('carry',k) for k in
                ('strict','reset','gravity','secant')))


def main():
    paths = [ROOT/f'check-{g}.json.gz' for g in range(8)]
    data = [pair.read(p) for p in paths]
    assert all(src.pins(list(map(Path,d['pins'])))==d['pins'] for d in data)
    rows = [r for d in data for r in d['rows']]
    assert [r['i'] for r in rows]==list(range(48))
    result = summarize(rows)
    cost = sum(d['cpu']+d['simulation'] for d in data)
    result.update(cpu=pair.cpu()+cost,pins=src.pins(paths+[Path(__file__)]))
    base.write(ROOT/'results.json.gz',result)


if __name__=='__main__':
    if sys.argv[1]=='results':
        main()
    else:
        group(int(sys.argv[1]))
