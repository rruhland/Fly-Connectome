"""Estimate a legal low strike's relative vertical offset from public observations."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt280_short_low_audit as survey
from . import tt277_innovation_echo as echo
from .tt19_view_full_game import digest_json
from .tt203_public_effect import detect
from .tt29_rally_physics import BladeIK
from .tt4_transfer_trial import _hash, _read, _write

ROOT = survey.ROOT
DONOR = (9550, 2)
DT = survey.DT


def collect(c, r, leg, ready):
    # Evaluator assigns an existing paid interval; RGB continuity, not native
    # microtime, estimates the contact and the relative pose used for learning.
    entry = r['placements']['delivered'][leg]
    begin = entry['far_contact']['time']
    later = next((x['far_contact']['time'] for x in r['placements']['delivered'] if x['leg']>leg), np.inf)
    points, enc, first = [], [], None
    with survey.stock.centered(ready), closing(survey.opponent.arena()) as a:
        cam, rig, stride, lo, hi = survey.stock.resources(a)
        ik = BladeIK(a)
        a.launch(r['shot'],card=c)
        a.partner.reset(seed=c['seed'])
        ref = np.asarray(ready).copy()
        with closing(cam):
            for k, u in enumerate(r['actions']):
                if begin <= k*DT < later and (first is None or k <= first+35):
                    q=a.joints
                    enc.append([k,*q.tolist(),*ik.pose(q[:5])[0].tolist()])
                    if not k%2:
                        fresh=detect(cam.capture(),rig)
                        if fresh is not None:
                            if first is None and fresh[1]<=-.91:
                                first=k
                            points.append([k,*fresh])
                ref=np.clip(ref+np.asarray(u)*stride,lo,hi)
                a.exchange(u,survey.stock.FAR_COMMAND)
        assert digest_json(a.events)==digest_json(r['events'])
        assert digest_json(a.point_placements())==digest_json(r['placements'])
    if first is None:
        raise ValueError('No publicly tracked near passage on the paid receipt')
    return dict(stereo=points,encoders=enc,gate=first,paid=bool(entry['near_landed']),
                actions_sha256=digest_json(r['actions']),events_sha256=digest_json(r['events']))


def template(row):
    if not row['paid']:
        raise ValueError('Need one actual received legal reward')
    event=echo.observe(row)
    if event['kind']!='observed_deflection' or event['outbound'][1]<=1.25:
        raise ValueError('No observable learner-caused forward departure on the paid tape')
    t=event['time_s']
    sp=np.asarray(row['stereo'])
    enc=np.asarray(row['encoders'])
    pre=sp[(sp[:,0]*DT<t-.003)&(sp[:,0]*DT>=t-.14)&(sp[:,2] < -.80)]
    if len(pre)<3:
        raise ValueError('Not enough already visible points to locate the paid inbound relation')
    tt=pre[:,0]*DT-t
    a=echo.initial.acceleration(echo.initial.velocity(tt,pre[:,1:4]))
    pos,v=echo.initial.linear(tt,pre[:,1:4]-.5*tt[:,None]**2*a)
    blade=np.array([np.interp(t,enc[:,0]*DT,enc[:,j]) for j in range(7,10)])
    return dict(learned_dz_m=float(pos[2]-blade[2]),ball_xyz_m=pos.tolist(),blade_xyz_m=blade.tolist(),
                incident_mps=v.tolist(),observed_time_s=t,optical=event)


def acquire():
    src,ready,games=survey.qualified(survey.ROLLS['before'])
    c,r,_=next(j for j in games if j[0]['id']==DONOR[0])
    data=collect(c,r,DONOR[1],ready)
    t=template(data)
    _write(ROOT/'donor-9550-public.json.gz',data)
    _write(ROOT/'donor-9550-lesson.json',dict(donor=dict(card=c,leg=DONOR[1]),source=str(src),
             source_sha256=_hash(src),public_sha256=_hash(ROOT/'donor-9550-public.json.gz'),**t))
    print(t,flush=True)


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    acquire()
