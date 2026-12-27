"""CL1649. Independently validate paired measurements, commands and expiry."""
import json
from pathlib import Path
import sys

import numpy as np

from . import measured_gap as trial, flicker_play_score as check, opening_effort_score as motor
from .measured_gap import ROOT, sim, job, fit, Vision
from .opening_effort_score import read, prior, audit, repeat, stop

MODES = ('base','gap')


def validate(row,allow):
    vision = Vision()
    frames = iter(row['detections'])
    active = False
    anchor = None
    missing = 0
    events = []
    for t in row['trace']:
        now = t['obs']['now']
        for actual in t['obs']['samples']:
            d = next(frames)
            w = d['wrist']
            stamp = d['gate']['stamp']
            assert stamp<=now==d['gate']['read'] and (not w or w['stamp']<=now)
            hand = w['ball'] if w and now-w['stamp']<=.068 else None
            v = vision.observe(dict(stamp=stamp,ball=d['ball'],face=d['face']),hand)
            if not d['ball']:
                missing += 1
                assert not actual
                continue
            if (allow and active and not v and missing==1 and anchor and vision.previous
                    and d['face'] and hand and now-stamp<=.068 and abs(w['stamp']-stamp)<=.052
                    and now-1/30-anchor[0]<=.12000001):
                dt = stamp-anchor[0]
                vy,vz = (np.subtract(vision.previous[1:],anchor[1:])/dt).tolist()
                if .04<=dt<=.085 and np.hypot(vy,vz)<=4.:
                    events.append(dict(i=t['i'],read=now,stamp=stamp,source=anchor[0],
                                       y=vision.previous[1],z=vision.previous[2],vy=vy,vz=vz))
                    v = dict(y=vision.previous[1],z=vision.previous[2],vz=vz)
            missing = 0
            anchor = vision.previous if v else None
            expected = dict(t=stamp+.5,y=v['y'],z=v['z'],vz=v['vz']) if v else None
            assert actual==expected
        active = bool(t['choice'])
    assert next(frames,None) is None
    return events


def compare(batch,mechanics,g,changed):
    ends = {k:stop.settle(b,mechanics) for k,b in batch.items()}
    checks = []
    equal = True
    for i,r in enumerate(batch['base']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common),
                    kind=sim.style(g,r['offer']),events=changed[i],first_difference=None)
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer','sign'))
            m = prior.measure(a,'base',common,ends[k][i])
            full = audit.interval(a)
            m['full_motion'] = audit.movement(a,full)
            m['active_length'] = len(full)
            m['expiry'] = next((t['i'] for t in a['trace'] if t['stopped']),None)
            assert not m['excess'] and (not m['end'] or m['end']['pitch']<=4)
            item[k] = m
        if equal:
            assert all(arms['gap'][n]==r[n] for n in ('prefix','warm','idle','local_body','cue'))
        for a,b in zip(r['trace'],arms['gap']['trace'],strict=True):
            if equal and a['obs']!=b['obs']:
                assert changed[i] and changed[i][0]['i']==a['i']
                assert a['measured']==b['measured'] and a['obs']['allowed']==b['obs']['allowed']
                equal = False
            if a['issued']!=b['issued']:
                assert not equal
                item['first_difference'] = a['i']
                break
        checks.append(item)
    return checks


def block(g):
    f = ROOT/f'cost-{g}.json'
    files = [Path(__file__),Path(trial.__file__),Path(prior.__file__),Path(check.__file__),
             Path(repeat.__file__),Path(motor.__file__),Path(stop.__file__),Path(audit.__file__),
             f,trial.path(g),sim.path(g,'cap')]
    rec = json.loads(f.read_bytes())
    assert fit.src.pins(list(map(Path,rec['pins'])))==rec['pins']
    with sim.config(),job.condition(g,sim.clock(g),'instant',[]) as src:
        mechanics = src.play.job.run.alternate(g)
    batch = dict(base=read(sim.path(g,'cap')),gap=read(trial.path(g)))
    rows = batch['gap']
    check.check_masks(rows,rec['log'],g)
    for r,frames in zip(rows,rec['receipts'],strict=True):
        stop.timing.verify(r,frames,sim.clock(g))
    assert not any(validate(r,False) for r in batch['base'])
    changed = [validate(r,True) for r in rows]
    proof = motor.verify(rows,'base')
    proof.update(reissued=repeat.replay(rows,g,'gap',trial.condition),
                 actuator=audit.receipts(rows,mechanics))
    checks = compare(batch,mechanics,g,changed)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,cpu=rec['cpu']+job.base.cpu(),
                  pins=fit.src.pins(files)),f,allow_nan=False)
        f.write('\n')


def summary(rows,k):
    stats = prior.summary(rows,k)
    stats['scores'] = {j:[r[k]['hits'] for r in rows if r['kind']==j] for j in sim.MISSING}
    stats['active_length'] = sum(r[k]['active_length'] for r in rows)
    stats['full_turns'] = {axis:sum(r[k]['full_motion'][axis]['fast'] for r in rows if r[k]['full_motion'])
                           for axis in ('issued','measured')}
    return stats


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==20
    stats = {k:summary(rows,k) for k in MODES}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,cpu=sum(d['cpu'] for d in data)+job.base.cpu(),
                  pins=fit.src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')
    for k,s in stats.items():
        print(k,s['hits'],s['reached'],s['gains'],s['losses'])


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
