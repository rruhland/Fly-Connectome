"""CL1115. Recover native body state after the preceding legal stroke."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import stroke_states as source,offer_capture as capture

ROOT = Path('artifacts/cl1115_recovery_clock')


def points(slot,files):
    files.update(Path(m.__file__) for m in (sys.modules[__name__],source,capture))
    for i,p,requests in source.points(slot,files):
        moves = list(requests.values())
        save = {prev['recovery']+4:(j,r) for (_,prev),(j,r) in zip(moves,moves[1:])}
        assert len(save)==p['offers']-1
        for t,(j,r) in save.items():
            near = p['placements']['delivered'][j-1]['near_contact']
            assert near['time']<t/60 and t<r['tick']
        yield i,p,save


def cases(slot,files):
    with patch.multiple(capture,ROOT=ROOT,points=points):
        yield from capture.cases(slot,files)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with patch.multiple(capture,ROOT=ROOT,points=points):
        capture.capture(int(sys.argv[1]))
