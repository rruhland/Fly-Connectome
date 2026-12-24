"""CL905. Reproduce perception, decisions, learning and native scoring."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import visual_prediction_play as study, grip_play_replay as check
from .visual_prediction_play import ROOT, ROLES, ANGLES, audit, play, job, game


def reissue(agent,deck,ready,i,g,feed,rgb):
    stride,lo,hi=agent.player.bank.limits[:,:5]
    agent.begin((-1,1)[i%2])
    agent.see(rgb)
    for k,p in enumerate(g['points']):
        assert feed.required_serve(deck,i,k)==(p['card'],p['shot'])
        agent.point()
        ref=np.array(ready[:5])
        paid={e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
        for j,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
            assert receipt==(j in paid)
            np.testing.assert_array_equal(ref,r)
            cmd=agent.step(receipt,x,np.array(q),ref)
            np.testing.assert_array_equal(u,np.r_[cmd,0.])
            ref=np.clip(ref+stride*cmd,lo,hi)
        agent.finish()
    assert agent.requests==g['requests']
    assert agent.learn()==g['lesson']


def same_physics(x,y):
    # Every command, observation, score, placement and event must be identical.
    # Wall times and internal predictions can differ between players.
    def material(g):
        return g['returns'],[{k:v for k,v in p.items() if k!='times'} for p in g['points']]
    return material(x)==material(y)


def replay(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt19_so101 as robot
    core=sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start=process_time()
    files={Path(__file__),Path(check.__file__),Path(w.G.S.C.speed.__file__)}
    players=[study.prepare(k,files) for k in range(len(ROLES))]
    ready=job.worker._read(w.G.S.C.NEAR.source.PLAN)['ready']
    stand=game.cap.opening.live.base.stand
    records=[]
    with stand.arena_context(),w.G.S.C.speed.fast_court():
        for b in range(slot,len(ANGLES),4):
            angle=ANGLES[b]
            blocks=[]
            for k,(deck,agent) in enumerate(players):
                block=audit.load(study.path(k,b),files)
                assert block['angle']==angle and block['role']==ROLES[k] and len(block['games'])==3
                assert block['feeds_sha256']==audit.digest(w.W.motor.G.FEEDS)
                if b:
                    agent.restore(audit.load(study.path(k,b-1),files)['state'])
                with np.load(study.frame_path(k,b)) as data:
                    if not k:
                        frames=data['images']
                    else:
                        np.testing.assert_array_equal(frames,data['images'])
                for i,(g,rgb) in enumerate(zip(block['games'],frames,strict=True),3*b):
                    reissue(agent,deck,ready,i,g,w.W,rgb)
                assert agent.state()==block['state']
                blocks.append(block)
            with (patch.object(robot,'_BLADE_TWIST',robot._BLADE_TWIST+angle),
                  w.W.court(ready) as (a,_),patch.object(w.N,'S',far),w.N.course(a),
                  w.G.S.C.NEAR.local.partner.enabled([])):
                play.blade_rotation.check_model(a.model,angle)
                a.max_steps=1000000
                launch=a.launch
                def observe(*args,**kwargs):
                    result=launch(*args,**kwargs)
                    if not captured:
                        np.testing.assert_array_equal(study.image(a,i),rgb)
                        captured.append(True)
                    return result
                for j,rgb in enumerate(frames):
                    i=b*3+j
                    captured=[]
                    games=[d['games'][j] for d in blocks]
                    references=[]
                    proofs={}
                    for k,g in enumerate(games):
                        other=next((u for u in proofs if same_physics(games[u],g)),None)
                        if other is None:
                            with patch.object(a,'launch',observe):
                                proofs[k]=check.repeat(w,a,g)
                            other=k
                        references.append(other)
                    assert captured
                    records.append(dict(index=i,roles=references,proofs=proofs))
                    print(slot,i,len(proofs),flush=True)
    study.save(ROOT/f'replay-{slot}.json',dict(records=records,cpu=process_time()-start),files)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    replay(int(sys.argv[1]))
