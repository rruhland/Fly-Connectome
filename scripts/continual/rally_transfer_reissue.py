"""CL1687. Replay selected near-rim strikes from launch under a temporary pan error."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np

from . import rally_transfer_native as run, tail_recovery
from .rally_transfer_native import capture, cpu, pins, digest, pan, ROOT

OUT = ROOT/'reissue.json'
PLAN = ROOT/'REISSUE.md'
LOCK = '84973c98ffc58f5f3739781cb3aa87875466b73b2cd10a951e1477f16a073968'
CASES = ((31,3), (34,0), (31,2), (20,6), (23,0))
COUNT = tail_recovery.COUNT


def schedule():
    for i, k in CASES:
        yield i, k, 'none', 0
    for where in ('award', 'strike'):
        for i, k in CASES[:3]:
            for sign in (1, -1):
                yield i, k, where, sign


def movement(record, trial, old, limits, k, where, sign):
    start, cue = pan.window(record)
    code = trial['fits'][k-2]['code'] if k else old['prior_code']
    t = round(old['f'][2]*60+code[10])
    prefix = np.zeros((cue-start,5))
    prefix[:pan.WIDTH] = pan.pulse(trial['offset'],limits)
    rates = np.vstack((prefix, trial['rates'][k]))
    j = None
    if where != 'none':
        j = {'award':0, 'strike':cue-start+t-2}[where]
        rates[j:j+2,0] += sign*COUNT*np.array([1.,-1.])/limits[0,0]
    assert np.max(abs(rates)) <= .8
    pos = np.array(record['obs'][start][3]) + limits[0]*rates.cumsum(axis=0)
    assert np.all(pos[:,0] >= limits[1,0]) and np.all(pos[:,0] <= limits[2,0])
    return rates, start, cue, j


def replay(a,w,shot,record,trial,old,before,limits,k,where,sign):
    rates,start,cue,j = movement(record,trial,old,limits,k,where,sign)
    expected = np.vstack((before[:cue-start], trial['q'][k]))
    card = record['card']
    a.launch(shot,card=card)
    a.partner.reset(seed=card['seed'])
    awards = 0
    obs = []
    for tick in range(600):
        if tick < start:
            assert a.joints[:5].tolist() == record['obs'][tick][2]
            u = np.array(record['actions'][tick])
        else:
            h = tick-start
            obs.append(a.joints[:5].copy())
            u = np.r_[rates[h],0.] if h < len(rates) else np.zeros(6)
        assert max(abs(u)) <= .8 and not u[5]
        cut = len(a.events)
        _,_,ended,limit,_ = a.exchange(u,w.W.motor.MP.FAR_COMMAND)
        assert not limit
        awards += sum(e['kind']=='legal_return' and e['side']==1 for e in a.events[cut:])
        if ended or awards == 3:
            break
    assert ended or awards == 3
    def prefix(events):
        return w.digest_json([e for e in events if e['step']<=cue])
    assert prefix(a.events) == prefix(record['events'])
    end = min(len(obs), len(expected))
    error = np.asarray(obs[:end])-expected[:end]
    results = a.point_placements()['delivered'][1]
    assert results['near_landed'] == (awards == 3)
    hit = results['near_contact'] is not None
    events = [e for e in a.events if e['step']>cue]
    if not sign:
        assert len(obs) >= len(expected)
        np.testing.assert_allclose(error,0.,atol=1.e-10,rtol=0.)
        prior = trial['tests'][0]
        assert hit == prior['hit'][k] and (awards == 3) == prior['legal'][k]
        if hit:
            event, = (e for e in events if e.get('collider')=='learner_racket')
            np.testing.assert_allclose(event['velocity'],prior['exit'][k][2:5],atol=1.e-8,rtol=0.)
    else:
        assert j < end
        np.testing.assert_allclose(error[:j+1],0.,atol=1.e-10,rtol=0.)
    return dict(id=trial['id'],shift=trial['shift'],offset=trial['offset'],choice=k,
                where=where,sign=sign,hit=hit,legal=awards == 3,checked=end,
                peak_counts=float(np.max(abs(error[:,0]))/COUNT),
                events=events,digest=w.digest_json(a.events))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert digest(PLAN) == LOCK
    assert digest(run.OUT) == 'd5041461c350c569df984d0ca6272f8dd5dba55c5c716faf250bc1f209c41e76'
    assert digest(ROOT/'results.json') == '1843d3a6aba92a0908cb6342fd74648fac3c7b5326aed034c0d2c2c7c14b42f2'
    trials = run.read(run.OUT)
    assert all(digest(k)==v for k,v in trials['pins'].items())
    records, source = capture.archives()
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as rival
    from scripts.experimental.tt4_transfer_trial import _read
    from . import offer_capture as old_capture

    stock = old_capture.game.cap.opening
    stand = stock.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__),PLAN,plan,run.OUT,ROOT/'results.json',run.STATES,
             capture.SOURCE,*capture.PANELS.values()}
    files.update(Path(m.__file__) for m in (w,w.W,w.N,rival,w.G.S.C.speed,stand,stock,
                                           old_capture,tail_recovery))
    games = {k:_read(path)['games'] for k,path in capture.PANELS.items()}
    checks = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',rival),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([]),
          np.load(run.STATES) as data):
        stock.geometry(a.model,'stock')
        a.max_steps = 1000000
        for i,k,where,sign in schedule():
            if cpu()>83:
                break
            record = records[i//3]
            point, = games[record['panel']][record['i']]['points']
            report = replay(a,w,point['shot'],record,trials['rows'][i],source['rows'][i//3],
                            data['before'][i],np.array(source['limits']),k,where,sign)
            checks.append(report)
            print(i,k,where,sign,report['legal'],report['peak_counts'],round(cpu(),2),flush=True)
    with OUT.open('x') as stream:
        json.dump(dict(rows=checks,pins=pins(files),cpu=cpu()),stream,allow_nan=False,indent=2)
        stream.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
