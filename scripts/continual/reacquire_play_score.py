"""CL1289. Independently confirm both new measurements and exact reconstructed velocity."""
from pathlib import Path
from unittest.mock import patch
from . import track_loss_score as base,reacquire_play as run
from .track_loss_score import parent


def verify(g):
    with patch.multiple(parent,run=run,ROLES=run.ROLES):
        return parent.verify(g)


def check(row,mode):
    if row['role'] not in run.ROLES:
        return base.inspect(row,mode)
    activation = next((t['obs']['now'] for t in row['trace'] if t['started']),None)
    assert activation==row['activation']
    interrupted = {e['stamp'] for e in row['interrupted']}
    assert all(activation is not None and run.outage.lost(s-activation) for s in interrupted)
    if mode=='stall':
        assert all(activation is None or not run.outage.lost(d['gate']['stamp']-activation)
                   for d in row['detections'])
    elif mode=='ball':
        assert {d['gate']['stamp'] for d in row['detections'] if activation is not None
                and run.outage.lost(d['gate']['stamp']-activation)}==interrupted
    else:
        assert mode=='clean' and not interrupted
    seen = []
    eye = run.Vision()
    data = iter(row['detections'])
    previous = stop = None
    for t in row['trace']:
        now = t['obs']['now']
        for p in t['obs']['samples']:
            d = next(data)
            stamp,ball,w = d['gate']['stamp'],d['ball'],d['wrist']
            if stamp in interrupted:
                assert ball is None
            hand = w['ball'] if w and now-w['stamp']<=.068 else None
            standard = eye.observe(dict(ball=ball,face=d['face'],stamp=stamp),hand)
            if standard:
                assert p==dict(t=stamp+.5,y=standard['y'],z=standard['z'],vz=standard['vz'])
            elif p is not None:
                assert previous and activation is not None and now>activation and stop is None
                assert hand and ball and abs(w['stamp']-stamp)<=.052
                u,v,r,*_ = eye.lock
                assert .5*r<ball[2]<1.85*r
                old,y0,z0 = previous
                dt = stamp-old
                assert .04<=dt<=.12
                y,z = .020*(ball[0]-u)/r,.020*(v-ball[1])/r
                assert (y-y0)**2+(z-z0)**2<=16*dt**2
                assert p==dict(t=stamp+.5,y=y,z=z,vz=(z-z0)/dt)
                seen.append(dict(stamp=stamp,previous=old,vz=p['vz']))
            if p is not None:
                previous = stamp,p['y'],p['z']
        if t['started'] and not t['stopped']:
            assert stop is None and previous and now-previous[0]<=.120000001
        if t['stopped'] and stop is None:
            stop = now-activation
    assert next(data,None) is None and seen==row['reacquired']
    return dict(seed=row['seed'],active=activation is not None,frames=len(interrupted),stop=stop,
                early=stop is not None and stop<.5,recovered=len(seen))


def main():
    refs = dict(ball=run.outage,stall=run.outage,online=run.previous)
    modes = dict(run.MODES,ball='ball',stall='stall')
    base.report(run,verify,{Path(__file__)},refs,modes,check)


if __name__=='__main__':
    main()
