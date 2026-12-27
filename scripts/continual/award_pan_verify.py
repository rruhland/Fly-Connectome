"""CL1645. Full native reissues of the changed awards and three contact cases."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import award_pan as pan, award_pan_capture as capture, late_meeting_verify as replay
from .award_pan_capture import ROOT, SOURCE, PANELS, cpu, history, pins
from .award_pan_score import TRIALS


def requests(trials):
    for i,r in enumerate(trials):
        # Both sides of the only changed nominal award, then the two
        # motivating openings and the new contact plus their legal siblings.
        if r['id']==12062 and r['shift'] and r['offset']>=0:
            yield i,0
        if (r['id'] in (11294,10669) and r['offset']==.5 or
                r['id']==11882 and r['offset']==-.5):
            yield i,int(not r['shift'])


def check(arena,w,shot,record,trial,before,limits,k):
    start,cue = pan.window(record)
    # The replay starts checking the altered movement at the public receipt.
    prefix = np.zeros((cue-start,5))
    prefix[:pan.WIDTH] = pan.pulse(trial['offset'],limits)
    case = dict(index=k,q=np.vstack((before[:len(prefix)],trial['q'][k])),
                rates=np.vstack((prefix,trial['rates'][k])))
    rerun = dict(record,requests=[record['requests'][0],dict(tick=start)])
    result = replay.check(arena,w,shot,rerun,case)
    test = trial['tests'][0]
    assert result['legal']==test['legal'][k] and result['hit']==test['hit'][k]
    if result['hit']:
        event, = [e for e in result['events'] if e.get('collider')=='learner_racket']
        np.testing.assert_allclose(event['velocity'],test['exit'][k][2:5],rtol=0.,atol=1.e-8)
    return dict(result,pan=trial['offset'],checked=len(case['q']))


def main():
    records,source = capture.archives()
    data = history.load(TRIALS)
    trials = data['rows']
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as rival
    from scripts.experimental.tt4_transfer_trial import _read
    from . import offer_capture as old_capture

    stock = old_capture.game.cap.opening
    stand = stock.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__),Path(replay.__file__),Path(capture.__file__),plan,TRIALS,SOURCE,
             ROOT/'cuts.npz',Path(pan.__file__),*PANELS.values()}
    files.update(Path(m.__file__) for m in (w,w.W,w.N,rival,w.G.S.C.speed,stand,stock,old_capture))
    games = {k:_read(path)['games'] for k,path in PANELS.items()}
    verified = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',rival),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([]),
          np.load(ROOT/'cuts.npz') as states):
        stock.geometry(a.model,'stock')
        a.max_steps = 1000000
        for i,k in requests(trials):
            row = records[i//3]
            point, = games[row['panel']][row['i']]['points']
            report = check(a,w,point['shot'],row,trials[i],states['before'][i],np.array(source['limits']),k)
            verified.append(report)
            print(report['id'],report['offset'],report['pan'],report['legal'],cpu(),flush=True)
    with (ROOT/'verification.json').open('x') as stream:
        json.dump(dict(verified=verified,pins=pins(files),cpu=cpu()),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
