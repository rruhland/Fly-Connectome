"""Return to table tennis immediately after acquiring a new flight response."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import so101_return_tasks as U,tt937_public_player as A,tt1071_unseen_switch as B
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt1074_revisit')
PLAN = ROOT/'protocol.json'
GAME = A.H.ROOT/'carry-03.json.gz'
BOUNCE = B.path('worn','hybrid')
S,O = A.S,A.O


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (U,A,A.policy,B)]+[GAME,BOUNCE,B.PLAN,A.H.PLAN,Path(__file__)]
    files.append(ROOT/'first-protocol.json')
    pins = _read(B.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,repair='Use the bounce world stride when reconstructing bounce commands. The table stride differed by one floating-point step at control one. Preserve exact equality.',method='Resume from TT905 after the 340, with '
        'TT1065 and TT1066 derived only from preceding experience. Reconstruct '
        'all wrist plus external commands from archived TT1071 worn observations. '
        'Save both memories to one file. Reload and return to native table '
        'tennis at the next TT905 assignment with the original external '
        'camera rig. Check every command, event, table memory and retained '
        'bounce estimate. User-selected task and camera changes. Tests '
        'retention via separated memory. No new roster or general skill claims.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    g,z = _read(GAME),_read(BOUNCE)
    assert z['protocol']==_hash(B.PLAN)
    assert _read(A.H.ROOT/'carry-02.json.gz')['end']==g['start']
    S.C.worker([2])
    court,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    court.max_steps = 1000000
    table = dict(rule=_read(A.H.PLAN)['rule'],state=g['start'])
    world = B.W.BounceWorld()
    limits = world.limits
    world.close()
    for u,v in zip(limits,(stride,lo,hi),strict=True):
        np.testing.assert_allclose(u,v,rtol=0,atol=1e-15)
    def player(data):
        return U.Player(limits,B.W.CENTER,B.W.RISE,data)
    agent = player(dict(table=table))
    agent.begin('bounce')
    assert agent.checkpoint()['bounce']==z['before']
    for args,u in zip(z['history'],z['trial']['actions'],strict=True):
        assert agent.step(*args).tolist()==u
    assert agent.checkpoint()['bounce']==z['after']
    agent.save(ROOT/'switched.json')
    agent = player(ROOT/'switched.json')
    assert agent.checkpoint()['table']==table
    n = 0
    with patch.object(S.M.C.core,'draw',A.H.E.W.A.DRAW):
        for pt in g['points']:
            with S.C.NEAR.local.partner.enabled([]):
                agent.begin('table')
                court.launch(pt['shot'],card=pt['card'])
                court.partner.reset(seed=pt['card']['seed'])
                eye = A.R.W.A.roi.observer(rig,court.control_dt,False,wide)
                ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
                for t,u in enumerate(pt['actions']):
                    q = court.joints.copy()
                    _,x,_,_,_ = eye.step(t,wide,q)
                    issued = agent.step(x,q,ref)
                    assert issued.tolist()==u
                    end,cap,info = O.advance(court,issued)
                    assert not cap
                    ref = np.clip(ref+stride*issued,lo,hi)
                    for event in info['events']:
                        if event['kind']=='legal_return':
                            agent.on_return(int(event['side']))
                    n += 1
                if pt['reason']=='arm_fault' and agent.table.waiting:
                    agent.on_arm_failure()
                assert digest_json(court.events)==digest_json(pt['events'])
    assert agent.checkpoint()['table']['state']==g['end']
    assert agent.checkpoint()['bounce']==z['after']
    agent.save(ROOT/'revisited.json')
    result = dict(protocol=_hash(PLAN),bounce=z['trial']['score'],updates=z['after']['trials'],
        table=g['returns'],bounce_controls=z['trial']['ticks'],table_controls=n,
        switched=_hash(ROOT/'switched.json'),revisited=_hash(ROOT/'revisited.json'))
    print(result)
    _write(ROOT/'summary.json',result)


if __name__=='__main__':
    globals()[sys.argv[1]]()
