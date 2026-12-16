"""CL328. Native environment with an unannounced change outside the actor."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import active_switch as actor,unassisted as game,joint_coupling_trials as job
from .unassisted import _read,_write,digest

ROOT = Path('artifacts/cl328_active_switch')


def source(panel):
    return Path('artifacts')/('tt2416_cl174_roster','tt2417_cl183_roster')[panel]/'allocation.json'


def setting(panel,i):
    return 0 if 8<=i<12 else (1,-1)[panel]


class Driver:
    def __init__(self,player,sign):
        self.player = player
        self.transform = job.interface(sign)

    def point(self):
        self.issued = []
        self.player.point()

    def step(self,paid,x,q,unused):
        u = self.player.step(paid,x,q)
        self.issued.append(u.tolist())
        return np.clip(self.transform@u,-.8,.8)


def prepare(arm,files,panel,online):
    deck = _read(source(panel))['deck']
    cases = job.ROOT/'case-0.json.gz'
    files.update((source(panel),cases))
    d,_ = job.practice.load(files)
    seen = set(d['launch'])|{r['launch'] for r in _read(cases)['rows']}
    assert len({c['id'] for c in deck['assessment']}-seen)==16
    return deck,actor.Player(arm,actor.memory.fit(d['q'][:,0],d['ref']),online)


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    panel,online = slot%2,slot<2
    plan = env.S.C.NEAR.source.PLAN
    m = actor.memory
    files = {Path(__file__),ROOT/'PROTOCOL.md',game.motor.BANK,body.MODEL,plan}
    stand = game.cap.opening.live.base.stand
    files.update(Path(o.__file__) for o in (stand,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,env.S.V,body,game.cap,
          actor,actor.credit_cue,m,m.evidence,m.evidence.policy,m.evidence.policy.previous,m.sensor,m.forward,
          m.prior,m.prior.servo,m.prior.table,m.prior.table.prior,m.prior.flight,job,job.practice,
          game,game.motor,game.motor.prior,game.motor.cam,game.motor.path))
    ready = _read(plan)['ready']
    deck,agent = prepare(body.Arm(),files,panel,online)
    from scripts.experimental import tt462_streak_match as feed
    files.update((Path(feed.__file__),Path(feed.measured()[0].__file__)))
    games = []
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for i,card in enumerate(deck['assessment']):
                driver = Driver(agent,setting(panel,i))
                points,count = [],0
                agent.begin((-1,1)[i%2])
                while True:
                    card,shot = feed.serve(deck,i,len(points))
                    p = game.point(a,res,env,roi,driver,shot,card,ready,count,len(points),w.W)
                    points.append(dict(p,issued=driver.issued))
                    count = p['closing_count']
                    if p['reason']=='arm_fault':
                        break
                games.append(dict(points=points,returns=count,complete=True,requests=agent.requests,history=agent.estimate.n))
                print(slot,i,count,agent.estimate.n,flush=True)
    _write(ROOT/f'live-{slot}.json.gz',dict(games=games,cpu=process_time()-start,online=online,feeds_sha256=digest(feed.motor.G.FEEDS),
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
