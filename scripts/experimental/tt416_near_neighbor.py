"""Test closed-loop tracking on other real nearby histories never supplied to this fit."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt416_intent_practice as t, tt416_intent_policy as m, tt416_on_source as source
from . import tt416_rate_repair as repair
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

PLAN=t.ROOT/'near-neighbor-plan.json'
TAPE=t.ROOT/'near-neighbor.json.gz'


def seal(state,docs):
    if PLAN.exists():return _read(PLAN)
    _,pool=t.course();excluded={r['id'] for r in t.seal()['training']};old=m.fit()
    out=[];used=set()
    for tag,want in [('lpositive',2),('rpositive',2),('mpositive',1)]:
        seats=[]
        for b in pool[tag]:
            if b['id'] in excluded:continue
            z=docs[b['source']];q=z['rows'][b['index']]['tt406']['sensor'][b['tick']]
            query=m.cue(np.array(q['x']),np.array(q['q']),np.array(q['ref']),state['home'])
            d=float(np.min(np.linalg.norm(state['winning_x']-query,axis=1)));seats.append((d,b))
        for d,b in sorted(seats,key=lambda x:(x[0],x[1]['id'],x[1]['leg'])):
            if b['id'] in used:continue
            out.append(dict(case=b,bucket=tag,distance=d));used.add(b['id'])
            if sum(q['bucket']==tag for q in out)==want:break
    p=dict(plan=_hash(t.PLAN),fit=_hash(m.FIT),repair=_hash(repair.FIT),cases=out,
           rationale='The nearest real distinct releases whose actual prior teacher succeeded, with two on each wing and one middle where available. '
               'Source sweeps used actual optically acquired starts. No release supplying a TT416 teaching cut or held exam appears. '
               'The previously actually earned goal is given to both controllers only for this tracking diagnosis, not a prospective multi-shot game.')
    _write(PLAN,p);return p


def old_teacher_suffix(a,res,eye,s,row):
    cam,rig,*_=res;t0=s['t'];j0=s['case']['leg'];rx=[];start=len(a.events);stop=False
    for j in range(t0,min(len(row['actions']),t0+t.LIMIT)):
        if j!=t0 and j%2==0:rx.append([j,t.readball(cam.capture(),rig)])
        action=row['actions'][j];a.exchange(action,t.MP.FAR_COMMAND)
        q={v['leg']:v for v in a.point_placements()['delivered']}
        if j0+1 in q and q[j0]['near_landed']:stop=True;break
        if a.terminated or a.truncated:break
    z=a.point_placements();d=np.array([v['step'] for v in a.events[start:] if v['kind']=='legal_return'])
    if not stop:
        return None
    sure=t.L.h.arrival(a.events,next(p for p in z['delivered'] if p['leg']==j0))
    actual_events=[v for v in row['events'] if v['time']<=a.data.time+1e-9]
    if digest_json(a.events)!=digest_json(actual_events) or sure!=s['case']['actual_arrival']:
        raise ValueError('Archived complete chronological teacher history not physically reissued')
    return t.optical.describe(rx,t0)


def run():
    docs=[_read(k) for k in t.TEACHER_SOURCES]
    with np.load(m.MODEL) as z:state=dict(z)
    fixed=repair.build_interp(docs);plan=seal(state,docs)
    learned={'original':lambda:m.Probe(state),'interpolation':lambda:repair.Repaired(fixed)}
    o=_read(TAPE) if TAPE.exists() else dict(protocol=_hash(PLAN),physical=[])
    completed={z['id'] for z in o['physical']}
    with t.batch.resources('mixed',docs[0]['ready']) as (a,res,field):
        for r in plan['cases']:
            i=r['case']['id']
            if i in completed:continue
            tag=r['case'];doc=docs[tag['source']];card,row=doc['cards'][tag['index']],doc['rows'][tag['index']]
            with patch.object(t.batch,'public_at',t.history):
                snap=t.batch.prepare(a,res,card,row,dict(id=i,role='mixed'),[tag])[tag['tick']]
            eye,s=snap.restore(a,res[1]);achieved=old_teacher_suffix(a,res,eye,s,row)
            g=None if achieved is None else m.descriptor(achieved)
            proof=[]
            if g is not None:
                j0=tag['tick']; suffix=row['tt406']['sensor'][j0:min(j0+t.LIMIT,len(row['actions']))]
                ref=dict(commands=[[b['tick'],b['x'],b['q'],b['ref'],row['actions'][b['tick']]] for b in suffix],
                         achieved_optical_departure=achieved)
                for role,actor in learned.items():
                    eye,s=snap.restore(a,res[1])
                    trial=source.direct_suffix(a,res,eye,s,actor(),g/m.GOAL_SCALE,ref)
                    proof.append(dict(role=role,trial=trial))
            o['physical'].append(dict(id=i,leg=tag['leg'],symbol=r['bucket'],distance=r['distance'],acted=proof,actual_teacher=achieved))
            _write(TAPE,o)
            print('TT416 independent close',i,[(r['role'],r['trial']['legal'],r['trial']['powered']) for r in proof],flush=True)
    return o


if __name__=='__main__':run()
