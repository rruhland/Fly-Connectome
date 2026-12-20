"""CL654. Switch arm memories once, then play three complete native starts."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import memory_fork as fork
from .memory_fork import job,guard,live,digest,_read

ROOT = Path('artifacts/cl654_exchange_play')
OFFSET,N = 8,3
ROLES = fork.ROLES


def reference(k,files):
    path = job.ROOT/k/f'live-{job.ROLES.index(k)}.json.gz'
    files.add(path)
    data = _read(path)
    assert all(digest(p)==v for p,v in data['pins'].items())
    return data['games']


def build(role,train,files):
    files.update((Path(__file__),Path(fork.__file__),Path(guard.__file__),ROOT/'PROTOCOL.md',
                  job.ROOT/'results.json',fork.ROOT/'results.json'))
    models = {}
    for k in ROLES:
        g = reference(k,files)
        a = models[k] = job.build(k,train,files)
        for i in range(OFFSET):
            assert fork.reissue(a,g[i],i)['identical']
            assert a.requests==g[i]['requests']
    return fork.exchange(models[role],models[ROLES[1-ROLES.index(role)]])


def run(k):
    from scripts.experimental import tt462_streak_match as feeds,tt462_streak_witness as verify
    full = _read(job.ALLOCATION)['deck']
    serve,required = feeds.serve,verify.required_serve
    with patch.object(live.panel,'ALLOCATION',job.ALLOCATION),patch.multiple(
            live,ROOT=ROOT,ROLES=ROLES,Rally=build,N=N),live.context(),patch.object(
            guard.cue,'eligible',guard.available),patch.object(feeds,'serve',
            lambda d,i,j:serve(full,i+OFFSET,j)),patch.object(verify,'required_serve',
            lambda d,i,j:required(full,i+OFFSET,j)):
        (live.game.run if k<2 else live.replay.run)(k%2)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
