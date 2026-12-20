"""CL651. Fresh active replication, with frozen and reset controls."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import moving_forecast as job
from .moving_forecast import live,game,replay
from .follow_games import fresh,panel

ROOT = Path('artifacts/cl651_fresh_motion')
RESERVE = ROOT.parent/'tt2425_cl651_roster'
ALLOCATION = RESERVE/'allocation.json'
ROLES = ('twice','reset','static','carry')
SEED = 31865100
N = 24
Base = live.Rally


def build(role,train,files):
    files.update((Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md',ALLOCATION))
    if role=='carry':
        return Base(role,train,files)
    agent = job.Rally('twice' if role=='reset' else role,train,files)
    if role=='reset':
        agent.player.role = 'reset'
    return agent


def run(arg):
    if arg=='allocate':
        with patch.multiple(fresh,ROOT=ROOT,RESERVE=RESERVE,ALLOCATION=ALLOCATION,SEED=SEED):
            fresh.allocate()
        return
    k = int(arg)
    with patch.object(panel,'ALLOCATION',ALLOCATION),patch.multiple(
            live,ROOT=ROOT,ROLES=ROLES,Rally=build,N=N),live.context():
        (game.run if k<4 else replay.run)(k%4)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(sys.argv[1])
