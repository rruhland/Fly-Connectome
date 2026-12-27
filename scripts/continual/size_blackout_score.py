"""CL1834. Verify the additional withheld event and its physical consequences."""
from pathlib import Path
import json
from unittest.mock import patch

import numpy as np

from . import size_blackout as study, flight_narrow_score as replay
from .size_blackout import ROOT,one,base,old
from .flight_narrow_score import pair,player,src


def window(events):
    """Time in seconds. Include the first following position even when no velocity is emitted."""
    start = next((j for j,x in enumerate(events) if x['reject']),None)
    if start is None:
        return
    previous = next((v for v in reversed(events[:start]) if v['accepted']),None)
    if previous is None:
        return
    next_pos = next((j for j in range(start+1,len(events)) if events[j]['accepted']),None)
    out = dict(last=previous['stamp'],rejected=events[start]['stamp'])
    if next_pos is None:
        return dict(out,available=False)
    x = events[next_pos]
    later = events[next_pos+1] if next_pos+1<len(events) else None
    return dict(out,available=True,position=x['read'],span=x['stamp']-previous['stamp'],
                age=x['read']-previous['stamp'],margin=.120-(x['read']-previous['stamp']),
                velocity=later['read'] if later and later['accepted'] else None)


def physical():
    data,pins = study.audit.desk_evidence.sources()
    rows = {}
    for i in range(51,59):
        marks = []
        for q in data['optical']:
            if int(q['id'])!=i or float(q['read_ms'])>=300:
                continue
            v = float(q['ball_radius_ratio'] or 0)
            marks.append(dict(stamp=float(q['frame_ms'])/1000.,read=float(q['read_ms'])/1000.,
                              reject=v>=1.45,accepted=.65<v<1.45 and q['point']=='1'))
        rows[str(i)] = window(marks)
    return rows,pins


def cut(q):
    # Index the first oversize in the baseline and mask only its successor.
    log = study.audit.trace(q,False)
    j = next(i for i,x in enumerate(log['rows']) if x['ratio'] and x['ratio']>=1.45)
    assert log['rows'][j]['active'] and j>0
    return j+1,log


def run(panel,i,q,files,constants,w,play,sim):
    j,log = cut(q)
    follows = log['rows'][j]['t']

    class Withheld(replay.StrictVision):
        def observe(self,view,wrist):
            if view['stamp']==follows:
                view = dict(view,ball=None)
            return super().observe(view,wrist)

    # Validate against the exposure timestamp established on the shared input.
    with patch.object(replay,'StrictVision',Withheld):
        r,proof,summary = replay.record(panel,i,'double',files,constants,w,play,sim,study.config)
    assert r['detections'][:j+1]==q['detections'][:j+1]
    # Derivative on the frame after the narrow rejection was already absent.
    assert r['detections'][j]['gate']['stamp']==follows
    diff = replay.compare(q,r)
    assert diff['start']['start']==diff['end']['start']
    poses = study.audit.trace(r,False)['rows']
    events = []
    for a,x in enumerate(poses):
        events.append(dict(stamp=x['t'],read=x['read'],reject=a in (j-1,j),
                           accepted=a!=j and x['ok']))
    stop = next((s['obs']['now'] for s in r['trace'] if s['stopped']),None)
    updates = [z['t']-.5 for s in r['trace'] for z in s['obs']['samples'] if z]
    assert not stop or stop-updates[-1]>.12-1.e-9
    return dict(double=summary,proof=proof,change=diff,clock=window(events),stop=stop,extra=follows)


def total(rows,role):
    def valid(batch,key):
        values = [x['motion'][key] for x in batch]
        seconds = sum(x['seconds'] for x in values)
        rapid = sum(x['fast'] for x in values)
        finite = [x['jerk_per_speed'] for x in values if x['jerk_per_speed'] is not None]
        return dict(seconds=seconds,rapid=rapid,rate=rapid/seconds if seconds else None,
                    jerk=float(np.mean(finite)) if finite else None,
                    unavailable=len(batch)-len(finite),peak_tail=max(x['tail'] for x in batch))
    with patch.object(base.outcomes,'movements',valid):
        return base.total(rows,role)


def main():
    files = [*study.inputs(),Path(__file__),*[Path(m.__file__) for m in
             (replay,replay.archived,replay.review,replay.checkup,pair,base.check,old)]]
    constants = old.archive.sim.constants()
    w = np.array(json.loads(player.FIT.read_bytes())['w'])[None]
    data = pair.read(study.DATA)
    roster = set(study.roster())
    rows = []
    with pair.runtime() as (play,sim):
        for row in data['rows']:
            panel,i = row['panel'],row['i']
            keep = {k:row[k] for k in ('seed','panel','i','level','strict','ordinary')}
            if (panel,i) in roster:
                srcfile = one.folder(panel,i)/f'active-{one.key(panel,i)}.json.gz'
                files.append(srcfile)
                q, = pair.read(srcfile)
                report = run(panel,i,q,files,constants,w,play,sim)
                print(row['seed'],row['strict']['n'],report['double']['n'],report['stop'],flush=True)
            else:
                assert not row['before']['rejected'] or min(row['before']['rejected'])-row['start']['start']>=5
                report = dict(double=row['strict'])
            rows.append(dict(**keep,**report))
    groups = dict(all=rows,affected=[r for r in rows if 'proof' in r])
    assert len(groups['affected'])==len(roster)
    stats = {k:{m:total(s,m) for m in ('ordinary','strict','double')} for k,s in groups.items()}
    real,hashes = physical()
    cost = sum(r['proof']['cpu'] for r in groups['affected'])
    base.write(ROOT/'results.json.gz',dict(rows=rows,stats=stats,real=real,
               pins=src.pins(files)|hashes,cpu=pair.cpu()+cost))


if __name__=='__main__':
    main()
