"""Check all-step direct interface parity with saved native games."""
from pathlib import Path
from time import process_time, perf_counter_ns
from unittest.mock import patch
import sys
import numpy as np
from . import so101_online as policy,tt905_confirmation as H,tt895_right_rehearsal as R
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

S,O = R.S,R.O
ROOT = policy.DEFAULT.parent
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    _write(policy.DEFAULT,dict(rule=p['rule'],state=p['start']))
    cases = [H.ROOT/f'carry-{i:02}.json.gz' for i in (0,12,19)]
    cases.append(H.C.ROOT/'carry-03.json.gz')
    files = [Path(__file__),Path(policy.__file__),H.PLAN,policy.DEFAULT,Path(R.__file__),Path(O.__file__),*cases]
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,cases=[str(f) for f in cases],
        method='Recreate every camera observation in four historical '
        'games. Compare every command, score update, terminal memory '
        'and physical event against TT905 or TT892. The standalone '
        'controller receives only the optical estimate, encoder and '
        'current joint reference plus public scorer events. Includes '
        'a missed feed, an immediate failure, a timing save and the '
        'TT892 specialist activation. Report control latency, excluding '
        'camera extraction, model setup, court and replay checks. '
        'Use recorded learning state at each game start. This is an '
        'implementation check, no new scores.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([2])
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.max_steps = 1000000
    agent = policy.OnlinePlayer()
    for x,y in zip(agent.motor.limits,(stride,lo,hi),strict=True):
        np.testing.assert_array_equal(x,y)
    records = []
    times = []
    with patch.object(S.M.C.core,'draw',H.E.W.A.DRAW):
        for i,src in enumerate(p['cases']):
            g = _read(Path(src))
            if i:
                agent.restore(dict(rule=agent.motor.rule,state=g['start']))
            assert agent.checkpoint()['state']==g['start']
            start = process_time()
            for j,pt in enumerate(g['points']):
                with S.C.NEAR.local.partner.enabled([]):
                    agent.begin_point()
                    a.launch(pt['shot'],card=pt['card'])
                    a.partner.reset(seed=pt['card']['seed'])
                    eye = R.W.A.roi.observer(rig,a.control_dt,False,wide)
                    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
                    labels = []
                    for t,u in enumerate(pt['actions']):
                        q = a.joints.copy()
                        _,x,_,_,_ = eye.step(t,wide,q)
                        tick = perf_counter_ns()
                        issued = agent.step(x,q,ref)
                        times.append(perf_counter_ns()-tick)
                        assert issued.tolist()==u,(i,j,t,issued,u)
                        end,cap,info = O.advance(a,issued)
                        assert not cap
                        ref = np.clip(ref+stride*issued,lo,hi)
                        for event in info['events']:
                            if event['kind']!='legal_return':
                                continue
                            side = int(event['side'])
                            paid = agent.waiting and side==1
                            note = agent.on_return(side)
                            if paid:
                                labels.append([True,note])
                    if pt['reason']=='arm_fault' and agent.waiting:
                        labels.append([False,agent.on_arm_failure()])
                    assert labels==[[v['legal'],v['eligibility']] for v in pt['credit']]
                    assert digest_json(a.events)==digest_json(pt['events'])
                    records.append(dict(i=i,j=j,controls=t+1,events=digest_json(a.events),n=len(labels)))
            saved = ROOT/f'after-{i:02}.json'
            agent.save(saved)
            agent.restore(saved)
            assert agent.checkpoint()['state']==g['end']
            print(i,len(times),round(process_time()-start,1),flush=True)
    t = np.array(times)/1e6
    stats = dict(n=len(t),milliseconds=np.percentile(t,[50,95,99,100]).tolist(),
        mean=float(t.mean()),over_60hz=int(sum(t>1000/60)))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),records=records,stats=stats,
        files=[_hash(ROOT/f'after-{i:02}.json') for i in range(len(p['cases']))]))


if __name__=='__main__':
    globals()[sys.argv[1]]()
