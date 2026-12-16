"""CL341. Direct joint returns with surface history carried across complete starts."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import active_attribution as update,active_switch_trials as roster
from .active_attribution import game,source,method,digest,_read,_write

ROOT = Path('artifacts/cl341_long_attribution')
ROLES = ('separate','original','frozen','robust')


class Robust(method.Memory):
    def __init__(self):
        super().__init__('robust')

    def write(self,f,design,label,legal):
        self.update(f,design,label,None)


def player(arm,role):
    if role=='separate':
        return update.Rally(arm,True)
    if role not in ROLES:
        raise ValueError(role)
    agent = source.Rally(arm,role!='frozen')
    if role=='robust':
        agent.player.memory = Robust()
    return agent


def deck_for(panel,files):
    src = roster.source(panel)
    batch = roster.job.ROOT/'case-0.json.gz'
    previous = update.ROOT/'results.json'
    old = set(roster.job.practice.load(files)[0]['launch'])
    old.update(r['launch'] for r in _read(batch)['rows'])
    old.update(r['launch'] for r in _read(previous)['rows'])
    files.update((src,batch,previous))
    deck = _read(src)['deck']
    assert len(deck['assessment'])==len({c['id'] for c in deck['assessment']}-old)==16
    return deck


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    from scripts.experimental import tt462_streak_match as feed
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot%4]
    os.sched_setaffinity(0,{core})
    start = process_time()
    panel,role = slot%2,ROLES[slot//2]
    plan = env.S.C.NEAR.source.PLAN
    files = {Path(__file__),ROOT/'PROTOCOL.md',game.motor.BANK,body.MODEL,plan}
    stand = game.cap.opening.live.base.stand
    m = game.policy
    files.update(Path(o.__file__) for o in (stand,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,env.S.V,body,game.cap,
          feed,feed.measured()[0],update,method,method.flight,roster,source,game.credit_cue,game.live,m,m.control,
          m.servo,m.table,m.table.prior,m.flight,game,game.motor,game.motor.prior,game.motor.cam,game.motor.path))
    ready = _read(plan)['ready']
    deck = deck_for(panel,files)
    agent = player(body.Arm(),role)
    games = []
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for i in range(len(deck['assessment'])):
                points,count = [],0
                agent.begin((-1,1)[i%2])
                while True:
                    card,shot = feed.serve(deck,i,len(points))
                    p = game.point(a,res,env,roi,agent,shot,card,ready,count,len(points),w.W)
                    points.append(p)
                    count = p['closing_count']
                    if p['reason']=='arm_fault':
                        break
                n = agent.player.memory.memory.n
                games.append(dict(points=points,returns=count,complete=True,requests=agent.requests,history=n))
                print(slot,i,count,n,flush=True)
    folder = ROOT/role
    folder.mkdir(exist_ok=True)
    _write(folder/f'live-{slot%4}.json.gz',dict(games=games,cpu=process_time()-start,role=role,panel=panel,
            feeds_sha256=digest(feed.motor.G.FEEDS),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
