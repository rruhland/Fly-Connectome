"""CL1634. Reissue selected alternative returns and new faults from launch."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np

from . import late_meeting_drive as drive, late_meeting_capture as capture
from .late_meeting_capture import ROOT,SOURCE,PANELS,cpu,pins,history


def check(arena,w,shot,row,case):
    card = row['card']
    arena.launch(shot,card=card)
    arena.partner.reset(seed=card['seed'])
    start = row['requests'][1]['tick']
    awards = 0
    for j in range(600):
        k = j-start
        if k<0:
            assert arena.joints[:5].tolist()==row['obs'][j][2]
            u = np.array(row['actions'][j])
        else:
            if k<len(case['q']):
                np.testing.assert_allclose(arena.joints[:5],case['q'][k],atol=1.e-10,rtol=0.)
            u = np.r_[case['rates'][k],0.] if k<len(case['rates']) else np.zeros(6)
        assert max(abs(u))<=.8 and not u[5]
        before = len(arena.events)
        _,_,ended,limit,_ = arena.exchange(u,w.W.motor.MP.FAR_COMMAND)
        assert not limit
        awards += sum(e['kind']=='legal_return' and e['side']==1 for e in arena.events[before:])
        if ended or awards==3:
            break
    assert ended or awards==3
    landed = arena.point_placements()['delivered'][1]
    assert landed['near_landed']==(awards==3)
    return dict(id=card['id'],offset=row['shift'],choice=case['index'],
                hit=landed['near_contact'] is not None,legal=awards==3,
                events=[e for e in arena.events if e['step']>start],digest=w.digest_json(arena.events))


def main():
    archive = ROOT/'drive.json.gz'
    trials = history.load(archive)['rows']
    old = history.load(SOURCE)['rows']
    requests = []
    for row,trial in zip(old,trials,strict=True):
        if row['shift'] or 'late' not in trial:
            continue
        result = trial['late']
        if result['selected'] is not None:
            requests.append((row,result,result['selected']))
        if result['hit'][drive.ZERO] and result['selected']!=drive.ZERO:
            requests.append((row,result,drive.ZERO))
    requests.sort(key=lambda x:x[2]==drive.ZERO)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as rival
    from scripts.experimental.tt4_transfer_trial import _read
    from . import offer_capture as old_capture

    stock = old_capture.game.cap.opening
    stand = stock.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__),Path(drive.__file__),Path(capture.__file__),plan,archive,SOURCE,*PANELS.values()}
    files.update(Path(m.__file__) for m in (w,w.W,w.N,rival,w.G.S.C.speed,stand,stock,old_capture))
    games = {k:_read(path)['games'] for k,path in PANELS.items()}
    verified = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',rival),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model,'stock')
        a.max_steps = 1000000
        for row,result,k in requests:
            if cpu()>29:
                break
            point, = games[row['panel']][row['i']]['points']
            report = check(a,w,point['shot'],row,result['cases'][str(k)])
            report.update(matched=report['hit']==result['hit'][k] and report['legal']==result['wins'][k])
            verified.append(report)
            print(report['id'],k,report['matched'],report['events'][-1]['kind'],cpu(),flush=True)
    record = dict(requested=len(requests),verified=verified,pins=pins(files),cpu=cpu())
    with (ROOT/'verification.json').open('x') as stream:
        json.dump(record,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
