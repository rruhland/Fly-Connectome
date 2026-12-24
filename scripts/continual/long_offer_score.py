"""Check every extended receipt including the held response after permission loss."""
from collections import Counter
from hashlib import sha256
import json
from itertools import groupby
import numpy as np
from . import (long_offer as study, face_policy as motor, exposure_play as play, exposure_score as base,
               first_repeat as prior, first_flight_score as flight, face_response as face)


def join(row,tail):
    assert (row['role'],row['seed'])==(tail['role'],tail['seed'])
    return dict(row,trace=row['trace']+tail['trace'],detections=row['detections']+tail['detections'],
                contacts=tail['contacts'],end=tail['end'])


def verify(row,step,original=None):
    rig=prior.rig_for(row['mode'],row['flex'])[0]
    world=play.desk.World(rig,row['seed'],'drop')
    world.flex.omega*=1.27 if row['swap'] else 1.
    trace=row['trace']
    assert [t['i'] for t in trace]==list(range(-15,study.LAST+1))
    cmd=np.zeros(5)
    stopped=allowed=False
    grant=iter(row['detections'])
    flight.inputs(row)
    for p,t in zip(face.packets(row),trace,strict=True):
        i=t['i']
        assert p['frames']==t['obs']['frames'] and p['now']==t['obs']['now']
        assert len(p['frames'])==len(t['obs']['samples'])
        for _ in p['frames']:
            gate=next(grant)['gate']
            if not allowed and gate['verified']:
                assert gate['read']>=0 and gate['clearance']>.1 and gate['evidence']
                allowed=True
        assert allowed==t['obs']['allowed']
        out=step(row['role'] if i==-15 else None,t['obs'])
        world.advance(i,out.pop('steps'))
        assert all(t[k]==v for k,v in out.items())
        assert not stopped or t['stopped']
        stopped=t['stopped']
        current=np.array(t['issued'])
        assert abs(current-cmd).max()<=8*360/4096 and abs(current).max()<=3
        if not allowed or stopped:
            assert np.array_equal(current,cmd)
        cmd=current
        if original is not None and i==study.FIRST-1:
            assert world.hits==original['contacts'] and world.end==original['end']
    assert next(grant,None) is None
    assert world.hits==row['contacts'] and world.end==row['end']


def metrics(row):
    r=base.evaluate(row)
    pause=next((j for j,t in enumerate(row['trace']) if t['stopped']),None)
    travel=None
    if pause is not None:
        q=np.array([t['measured'] for t in row['trace'][pause:]])
        travel=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum())
    longest=max([sum(group) for active,group in groupby(r['active']) if active]+[0])
    return dict(r,longest=longest,travel=travel,triple=r['active'][1:4]==[True]*3)


def summarize(g):
    def median(values):
        return float(np.median(values)) if values else None
    return dict(base.summarize(g),triple=sum(t['triple'] for t in g),
                ends=dict(Counter(r['end'] or 'open' for r in g)),
                terminal_ready=sum(r['end'] is not None and r['ready'] for r in g),
                median_post_stop_deg=median([r['travel'] for r in g if r['travel'] is not None]),
                at_least=[sum(r['longest']>=i for r in g) for i in range(1,9)],
                best_seeds=[r['seed'] for r in g if r['longest']==max(t['longest'] for t in g)])


def main():
    groups={k:[] for k in motor.ROLES}
    hashes={}
    with play.engine('face_policy') as engine:
        for i in range(4):
            p=study.ROOT/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            memory={}
            for orig,tail in zip(study.source(i),play.read(p),strict=True):
                r=join(orig,tail)
                k=r['role']
                step=motor.exchange(engine,r,memory.get(k))
                verify(r,step,orig)
                before,after=map(metrics,(orig,r))
                memory[k]=orig['memory']
                assert all(not v or after['active'][j] for j,v in enumerate(before['active']))
                after.update(added=sum(after['active'])-sum(before['active']),
                             open_before=orig['end'] is None,
                             completed=sum(1 for a,b in zip(before['active'],after['active']) if b and not a),
                             before=before['longest'],sign=r['sign'])
                groups[k].append(after)
    scores={k:summarize(g) for k,g in groups.items()}
    for k,g in groups.items():
        s=scores[k]
        s.update(added=sum(t['added'] for t in g),open_before=sum(t['open_before'] for t in g),
                 completed=sum(t['completed'] for t in g),gained=sum(t['added']>0 for t in g))
        print(k,{c:s[c] for c in ['open_before','completed','added','pair','triple','gained','ends',
                                   'terminal_ready','at_least','median_post_stop_deg','best_seeds']},
              s['motion']['actual'])
    (study.ROOT/'results.json').write_text(json.dumps(dict(scores=scores,groups=groups,hashes=hashes),
                                                     allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
