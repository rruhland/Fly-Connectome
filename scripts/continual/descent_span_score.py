"""CL1835. Reconstruct the endpoints on own images and challenge velocity and identity."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import descent_span as study, size_blackout_score as previous
from .descent_span import ROOT,one,old,double
from .size_blackout_score import replay,base,player,pair,src


def observation(row):
    # The full two-loss history first provides the common physical prefix.
    # Apply a separate wider readout on the marks solely to audit the sign.
    j,data = previous.cut(row)
    d = row['detections']
    source,gone,after = d[j-2],d[j],d[j+1]
    raw = one.audit.measured_gap.Gap()
    before = None
    event = None
    for k,obs in enumerate(d[:j+2]):
        a,w = obs['gate'],obs['wrist']
        b,t,now,f = obs['ball'],a['stamp'],a['read'],obs['face']
        p = raw.position(dict(stamp=t,ball=b,face=f),w,now,data['rows'][k]['active'])
        if k==j-2 and p:
            before = (t,p['y'],p['z'],p['vz'])
        if k==j+1 and before and b and one.audit.usable(b,raw.lock):
            actual = data['rows'][k]['active']
            paired = bool(f and w and w['ball'] and 0<=now-t<=.068 and 0<=now-w['stamp']<=.068
                          and abs(t-w['stamp'])<=.052)
            if actual and paired:
                p0,y,z,vz = before
                v = raw.previous
                elapsed = t-p0
                def test(m):
                    return study.secant(before,m,t,now,True)
                est = test(v)
                if est:
                    assert .085<elapsed<=.115 and now-1/30-p0<=.12000001
                    assert np.isclose((v[2]-z)/elapsed,est['vz']) and (v[2]-z)/elapsed<-.15
                    assert abs(y-v[1])<.033 and vz<-.15
                    lateral = sum(test((t,v[1]+s*.020,v[2])) is not None for s in (-1,1))
                    vertical = sum(test((t,v[1],v[2]+s*.020)) is not None for s in (-1,1))
                    event = dict(time=t,read=now,anchor=p0,velocity=est['vz'],lateral=lateral,vertical=vertical,
                                 contrast=p['vz'] if p else None,packet=est)
    return gone['gate']['stamp'],after['gate']['stamp'],event


def one_run(row,files,constants,w,play,sim):
    panel,i = row['panel'],row['i']
    path = double.ROOT/panel/str(i//24)/f'active-{one.key(panel,i)}.json.gz'
    files.append(path)
    q, = pair.read(path)
    skip,mark,event = observation(q)

    class Restored(replay.StrictVision):
        def observe(self,view,wrist):
            stamp = view['stamp']
            if stamp==skip:
                view = dict(view,ball=None)
            result = super().observe(view,wrist)
            if stamp==mark and event:
                assert not result
                return event['packet']
            return result

    with patch.object(replay,'StrictVision',Restored):
        r,proof,summary = replay.record(panel,i,'span',files,constants,w,play,sim,study.config)
    prefix = lambda x:[d for d in x['detections'] if d['gate']['stamp']<=mark]
    assert prefix(q)==prefix(r)
    change = replay.compare(q,r)
    if not event:
        assert change['changes']==0
    print(row['seed'],row['double']['n'],summary['n'],bool(event),flush=True)
    return dict(span=summary,event=event,comparison=change,reissue=proof)


def main():
    original = double.ROOT/'results.json.gz'
    files = [*study.inputs(),original,Path(__file__),*[Path(m.__file__) for m in
             (previous,replay,replay.archived,replay.review,replay.checkup,pair,base.check,old)]]
    data = pair.read(original)
    constants = old.archive.sim.constants()
    w = np.array(json.loads(player.FIT.read_bytes())['w'])[None]
    rows = data['rows']
    with pair.runtime() as (play,sim):
        for r in rows:
            if 'proof' in r:
                r.update(one_run(r,files,constants,w,play,sim))
            else:
                r['span'] = r['double']
    active = [r for r in rows if 'proof' in r]
    groups = dict(all=rows,affected=active)
    stats = {k:{m:previous.total(v,m) for m in ('ordinary','strict','double','span')}
             for k,v in groups.items()}
    cost = sum(r['reissue']['cpu'] for r in active)
    base.write(ROOT/'results.json.gz',dict(rows=rows,stats=stats,pins=src.pins(files),cpu=pair.cpu()+cost))


if __name__=='__main__':
    main()
