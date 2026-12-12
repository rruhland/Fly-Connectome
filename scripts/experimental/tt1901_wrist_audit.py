"""Reconstruct wrist optics and commands from public detections and encoders."""
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np

from . import tt1900_wrist_priors as T
from .tt29_vision import Lens,JointLink,EncoderCamera
from .tt4_transfer_trial import _read,_write,_hash


def survey(data):
    links = tuple(JointLink(**{k:np.array(v) if isinstance(v,list) else v
                              for k,v in link.items()}) for link in data['links'])
    result = EncoderCamera(links,Lens(**data['lens']),data['gripper_links'])
    # All variants receive only the installation guess at the gripper.
    assert T.survey(T.P.H.initial(result))==data
    return result


def sample(src,p,seed,key,arm):
    path = src.ROOT/f'{seed}-{arm}.json.gz'
    z = _read(path)
    assert z['protocol']==_hash(src.PLAN) and z['arm']==arm and z['profile']==key
    t,proof = z['trial'],z['proof']
    assert t['view']=='wrist' and t['seed']==seed and t['physics']==p['physics'][key]
    assert len(z['history'])==len(t['actions'])==t['ticks']<=p['cap']
    assert t['reason'] or t['ticks']==p['cap']
    assert proof['trace']==t['motor']['goals_and_force_sha256'] and proof['gap']>0
    lens,body,response = src.ARMS[arm]
    with src.body(body):
        m = T.Actor(survey(z['survey']),np.array(z['limits']),
                    _read(T.P.J.FIT) if lens else None,p['transfer'] if response else None)
        assert m.bounce.state()==z['state'] and m.bounce.trials==0
        assert isinstance(m.bounce.arm,T.N.Nominal)==(not body)
        assert bool(m.calibration.count)==bool(lens)
        m.begin('bounce')
        for (obs,q,ref,x),u in zip(z['history'],t['actions'],strict=True):
            sight = None if obs is None else SimpleNamespace(center=np.array(obs[:2]),radius=obs[2])
            assert m.command(sight,np.array(q),np.array(ref),obs).tolist()==u
            assert m.history[-1][-1]==x
        assert m.bounce.state()==z['state']
    awards = [e for e in t['events'] if e['kind']=='bounce']
    assert len(awards)==len(proof['verified'])==t['score']
    assert [e['index'] for e in awards]==[i for i,stamp in proof['verified']]
    count = next((i for i,e in enumerate(awards) if e['index']!=i+1),len(awards))
    heights = [e['rise']*1000 for e in awards[:count]]
    errors = [abs(h-p['target']*1000) for h in heights]
    changes = m.bounce.updates
    return z,dict(source=_hash(path),count=count,score=t['score'],ticks=t['ticks'],
                  gap_m=proof['gap'],censored=t['reason'] is None,reason=t['reason'],
                  collider=t['events'][-1].get('collider'),rise_mm=heights,
                  first_error_mm=errors[0] if errors else None,
                  first_ten_mae_mm=mean(errors[:10]) if count>=10 else None,
                  updates=changes,lag_seconds=m.bounce.delay,
                  first_apex_step=awards[0]['step'] if count else None,
                  first_observation=next((i for i,v in enumerate(z['history']) if v[-1]),None))


def compare(base,z):
    t,u = base['trial'],z['trial']
    assert base['survey']==z['survey'] and base['limits']==z['limits']
    assert t['events'][0]==u['events'][0]
    diff = next((i for i,(a,b) in enumerate(zip(t['actions'],u['actions'])) if a!=b),None)
    n = min(t['ticks'],u['ticks']) if diff is None else diff+1
    # Differing lens calibrations deliberately produce differing positions.
    for a,b in zip(base['history'][:n],z['history'][:n],strict=True):
        assert a[:3]==b[:3]
    return diff


def analyze(src=T):
    p = src.check()
    rows = []
    for seed,key in T.JOBS:
        base,f = sample(T,T.check(),seed,key,'full')
        row = dict(seed=seed,profile=key)
        for arm in src.ARMS:
            z,r = (base,f) if arm=='full' else sample(src,p,seed,key,arm)
            row[arm] = dict(r,first_diff=compare(base,z))
        rows.append(row)
    stats = {}
    for a in src.ARMS:
        starts = [r[a]['first_error_mm'] for r in rows if r[a]['count']]
        ten = [r[a]['first_ten_mae_mm'] for r in rows if r[a]['count']>=10]
        stats[a] = dict(first=len(starts),ten=len(ten),capped=sum(r[a]['censored'] for r in rows),
                        first_mae_mm=mean(starts) if len(starts)==len(rows) else None,
                        ten_mae_mm=mean(ten) if len(ten)==len(rows) else None)
    ok = None if src is not T else stats['full']['ten']>=2 and stats['full']['ten']>stats['cold']['ten']
    return dict(protocol=_hash(src.PLAN),audit=_hash(Path(__file__)),rows=rows,stats=stats,passed=ok)


if __name__=='__main__':
    out = analyze()
    _write(T.ROOT/'summary.json',out)
    print(out['stats'],out['passed'])
