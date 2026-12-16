"""CL351. Direct joint returns with surface history carried across complete starts."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import active_attribution as update,active_switch_trials as roster
from .active_attribution import game,source,method,digest,_read,_write

from contextlib import contextmanager
import numpy as np
from . import center_play as center

ROOT = Path('artifacts/cl351_active_surfaces')
ROLES = ('last','all','frozen','fixed')
LEVELS = (65,65,65,24,24,65,65,65,53,53,53,24,24,53,53,53)
ROSTERS = ('tt2414_cl167_roster','tt2415_cl169_roster')


class Estimates(game.policy.Stream):
    def __init__(self,which):
        super().__init__('empirical')
        self.which = which
        self.count = 0

    def write(self,f,d,label,legal):
        if self.which in ('fixed','frozen'):
            return
        if self.which=='last':
            self.memory = game.policy.table.Memory()
        super().write(f,d,label,legal)
        self.count += 1

    def read(self,f,d):
        if self.which=='fixed':
            theta = np.array([-.10,.08])
            return f+d@theta,theta
        return super().read(f,d)


def player(arm,role):
    assert role in ROLES
    result = center.Rally(arm,True)
    result.player.memory = Estimates(role)
    return result


def deck_for(panel,files):
    path = ROOT.parent/ROSTERS[panel]/'allocation.json'
    files.update((path,Path(center.__file__),Path(center.motor.__file__),Path(center.motor.job.__file__),
                  Path(center.motor.forecast.__file__),center.motor.forecast.optics.gap.DATA))
    return _read(path)['deck']


@contextmanager
def material(a,level,record):
    # Change only the physical arena. The actor cannot access this context.
    table = a.model.geom('table')
    assert table.solref[1]==-24.
    original = a.exchange
    def exchange(*args,**kwargs):
        damping = level if a.ball[1]<0 else 24
        table.solref[1] = -damping
        record.append(int(-table.solref[1]))
        return original(*args,**kwargs)
    try:
        with patch.object(a,'exchange',exchange):
            yield
    finally:
        table.solref[1] = -24.


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    from scripts.experimental import tt462_streak_match as feed
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot%4]
    os.sched_setaffinity(0,{core})
    start = process_time()
    role = ROLES[slot]
    plan = env.S.C.NEAR.source.PLAN
    files = {Path(__file__),ROOT/'PROTOCOL.md',game.motor.BANK,body.MODEL,plan}
    stand = game.cap.opening.live.base.stand
    m = game.policy
    files.update(Path(o.__file__) for o in (stand,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,env.S.V,body,game.cap,
          feed,feed.measured()[0],update,method,method.flight,roster,source,game.credit_cue,game.live,m,m.control,
          m.servo,m.table,m.table.prior,m.flight,game,game.motor,game.motor.prior,game.motor.cam,game.motor.path))
    ready = _read(plan)['ready']
    decks = [deck_for(k,files) for k in (0,1)]
    agent = player(body.Arm(),role)
    games = []
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for i,level in enumerate(LEVELS):
                deck = decks[i//8]
                points,count = [],0
                agent.begin((-1,1)[i%2])
                while True:
                    card,shot = feed.serve(deck,i%8,len(points))
                    damping = []
                    with material(a,level,damping):
                        p = game.point(a,res,env,roi,agent,shot,card,ready,count,len(points),w.W)
                    p['damping'] = damping
                    points.append(p)
                    count = p['closing_count']
                    if p['reason']=='arm_fault':
                        break
                n = agent.player.memory.count
                games.append(dict(points=points,returns=count,complete=True,requests=agent.requests,history=n))
                print(slot,i,count,n,flush=True)
    folder = ROOT/role
    folder.mkdir(exist_ok=True)
    _write(folder/f'live-{slot%4}.json.gz',dict(games=games,cpu=process_time()-start,role=role,
            feeds_sha256=digest(feed.motor.G.FEEDS),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
