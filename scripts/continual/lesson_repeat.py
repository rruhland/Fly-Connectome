"""CL371. Capture disjoint launches and independent requested halves."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import lesson_capture as cap
from .lesson_capture import ANGLES,actor,blade,digest,_read,_write

ROOT = Path('artifacts/cl371_lesson_repeat')


def design(files):
    paths = [ROOT.parent/f'tt{i}_cl{j}_roster/allocation.json' for i,j in ((2415,169),(2418,255))]
    cards = []
    for path in paths:
        files.add(path)
        deck = _read(path)['deck']
        cards.extend((r,deck['shots'][str(r['id'])]) for r in deck['assessment'])
    seen = set()
    for src in [cap.ROOT/'live-0.json.gz']+[actor.fit.ROOT/f'case-{i}.json.gz' for i in range(4)]:
        files.add(src)
        seen.update(r['id'] for r in _read(src)['rows'])
    assert len({c['id'] for c,_ in cards}-seen)==len(cards)==32
    rng = np.random.default_rng(371)
    order = rng.permutation(32)
    signs = rng.permutation([-1,1]*16)
    return [(*cards[j],int(s)) for j,s in zip(order,signs,strict=True)]


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    from scripts.experimental import tt1432_long_cut as long,tt19_so101 as robot
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    plan = env.S.C.NEAR.source.PLAN
    game = actor.game
    stand = game.game.cap.opening.live.base.stand
    files = {Path(__file__),ROOT/'PROTOCOL.md',actor.BANK,plan,body.MODEL,game.game.motor.BANK}
    files.update(Path(m.__file__) for m in (cap,actor,game,game.game,game.source,game.game.live,actor.policy,
        actor.policy.servo,stand,blade,robot,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,env.S.V,body,
        long,long.P.cache,long.P.V))
    cards = design(files)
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
            for i,(card,shot,sign) in enumerate(cards):
                agent.begin(sign)
                try:
                    r,cut = cap.opening(a,res,env,roi,agent,shot,card,ready,long,m)
                except AssertionError:
                    # CL370 assumes an incoming shot on every start. Never
                    # drop an arm fault or count an unplayable original feed.
                    if agent.requests or not a.events or a.events[-1]['kind']!='point':
                        raise
                    result = w.W.native_stats(a.events)
                    if result['far'] or result['near']:
                        raise
                    r = dict(id=card['id'],req=dict(sign=sign),absent=True,obs=[],actions=[],
                             hit=False,side=0,events=list(a.events),referee=result)
                    cut = None
                assert r['req']['sign']==sign
                rows.append(r)
                cuts.append(cut)
                print(slot,i,r['hit'],r['side'],flush=True)
    path = ROOT/f'cuts-{slot}.npz'
    idx = [j for j,r in enumerate(cuts) if r is not None]
    np.savez_compressed(path,index=idx,**{k:np.stack([cuts[j][k] for j in idx]) for k in cuts[idx[0]]})
    files.add(path)
    _write(ROOT/f'live-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,settings=settings,
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
