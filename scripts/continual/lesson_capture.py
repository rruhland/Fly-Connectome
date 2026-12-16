"""CL370. Reobserve a single live stroke with each hidden grip."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import live_inverse as actor,blade_rotation as blade
from .live_inverse import game,_read,_write,digest

ROOT = Path('artifacts/cl370_single_lesson')
ANGLES = (0.,.11,-.11)


def opening(a,res,env,roi,agent,shot,card,ready,long,m):
    camera,rig,stride,lo,hi = res
    a.launch(shot,card=card)
    a.partner.reset(seed=card['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    ref = np.array(ready)
    receipt = False
    actions,obs = [],[]
    agent.point()
    cut = last = None
    for t in range(300):
        q = a.joints.copy()
        _,x,*_ = sensor.step(t,camera,q)
        x = None if x is None else x.tolist()
        cmd = agent.step(receipt,x,q,ref)
        if agent.requests and cut is None:
            assert agent.requests[0]['tick']==t and last is not None
            ctrl = a.data.ctrl[a._arm_ids[1][2]].copy()
            np.testing.assert_allclose(ctrl[:5],ref[:5],atol=1.e-10,rtol=0.)
            params = (np.zeros_like(m.actor.gain),q.copy(),last,ctrl,m.limits[0])
            state = long.P.cache._Cut.capture(a,params)
            cut = dict(state=state.state,received=state.received,q=q.copy(),prev=last,ref=ctrl,
                       latch=long.P.V.table_contact(a.events,t))
        last = q.copy()
        obs.append([receipt,x,q[:5].tolist(),ref[:5].tolist()])
        u = np.r_[cmd,0.]
        assert np.max(abs(u))<=.8
        actions.append(u.tolist())
        ref = np.clip(ref+stride*u,lo,hi)
        before = len(a.events)
        _,_,done,limit,_ = a.exchange(u,env.S.MP.FAR_COMMAND)
        assert not limit
        receipt = any(e['kind']=='legal_return' and e['side']==1 for e in a.events[before:])
        if done or (receipt and agent.requests):
            break
    else:
        raise RuntimeError('unresolved opening')
    assert len(agent.requests)==1
    paid = [e for e in a.events if e['kind']=='legal_return' and e['side']==1][1:]
    contacts = [e for e in a.events if e['kind']=='contact' and e['side']==1]
    return dict(id=card['id'],req=agent.requests[0],obs=obs,actions=actions,events=list(a.events),
                hit=bool(contacts),side=(1 if paid[0]['location'][0]>=0 else -1) if paid else 0),cut


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    from scripts.experimental import tt462_streak_match as feed,tt1432_long_cut as long,tt19_so101 as robot
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    plan = env.S.C.NEAR.source.PLAN
    stand = game.game.cap.opening.live.base.stand
    src = actor.ROOT/'imitate/live-2.json.gz'
    files = {Path(__file__),ROOT/'PROTOCOL.md',actor.BANK,src,plan,body.MODEL,game.game.motor.BANK}
    files.update(Path(m.__file__) for m in (actor,game,game.game,game.source,game.game.live,actor.policy,
        actor.policy.servo,stand,blade,robot,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,env.S.V,body,feed,
        feed.measured()[0],long,long.P.cache,long.P.V))
    deck = game.deck_for(files)
    history = _read(src)
    assert all(digest(k)==v for k,v in history['pins'].items())
    agent = actor.player(body.Arm(),'imitate')
    ready = _read(plan)['ready']
    rows,cuts = [],[]
    with stand.arena_context(),patch.object(robot,'_BLADE_TWIST',robot._BLADE_TWIST+ANGLES[slot]):
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        settings = blade.check_model(a.model,ANGLES[slot])
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for i,g in enumerate(history['games']):
                agent.begin((-1,1)[i%2])
                card,shot = feed.serve(deck,i,0)
                r,cut = opening(a,res,env,roi,agent,shot,card,ready,long,m)
                p = g['points'][0]
                assert r['id']==p['card']['id']
                if not slot:
                    n = len(r['obs'])
                    assert r['obs']==p['obs'][:n] and r['actions']==p['actions'][:n]
                    assert w.digest_json(r['events'])==w.digest_json([e for e in p['events'] if e['step']<=n])
                rows.append(r)
                cuts.append(cut)
                print(slot,i,r['hit'],r['side'],flush=True)
    assert len(rows)==24
    path = ROOT/f'cuts-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in cuts]) for k in cuts[0]})
    files.add(path)
    _write(ROOT/f'live-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,settings=settings,
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
