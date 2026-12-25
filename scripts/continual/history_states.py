"""CL1064. Save native approach states and group them by their actual point."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import sample_games as prepared
from .sample_games import live,worker
from .body_crossover import panel,digest

ROOT = Path('artifacts/cl1064_history_states')
RECORDER = panel.recorder
STREAMS = ((live,'fixed'),(prepared,'fixed'),(live,'carry'),(prepared,'carry'))


def paths(slot):
    m,k = STREAMS[slot]
    j = live.ROLES.index(k)
    return m.ROOT/k/f'live-{j}.json.gz',m.ROOT/k/f'replay-{j}.json'


def load(slot,files):
    pair = paths(slot)
    files.update((*pair,Path(__file__),Path(RECORDER.__file__),Path(live.__file__),Path(prepared.__file__)))
    data,proof = map(worker._read,pair)
    for d in (data,proof):
        assert all(digest(f)==v for f,v in d['pins'].items())
    assert data['role']==STREAMS[slot][1] and len(data['games'])==len(proof['proofs'])==12
    return data


def points(slot,files):
    for i,g in enumerate(load(slot,files)['games']):
        requests = iter(g['requests'])
        offset = 0
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        for point,p in enumerate(g['points']):
            save = {}
            for j in range(p['offers']):
                r = next(requests)
                tick = r['tick']-offset
                assert 0<tick<len(p['obs']) and tick not in save
                save[tick] = (j,dict(r,game=i,point=point,offset=offset))
            if save:
                yield 100*i+point,p,save
            offset += len(p['obs'])
        assert next(requests,None) is None


def cases(slot,files):
    with patch.multiple(RECORDER,ROOT=ROOT,points=points):
        yield from RECORDER.cases(slot,files)


if __name__=='__main__':
    with patch.multiple(RECORDER,ROOT=ROOT,points=points):
        RECORDER.capture(int(sys.argv[1]))
