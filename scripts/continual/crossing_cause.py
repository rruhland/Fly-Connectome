"""CL1559. Capture the actual corrected player's native starts, after complete play."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import crossing_games as games, offer_capture as capture
from . import active_attribution_score as review

ROOT = Path('artifacts/cl1559_crossing_cause')


def load(files):
    histories = []
    for i,role in enumerate(games.ROLES):
        path = games.ROOT/role/f'live-{i}.json.gz'
        files.add(path)
        data = capture._read(path)
        assert all(capture.digest(k)==v for k,v in data['pins'].items())
        histories.append(data['games'])
    return histories


def first_decision(a,b):
    diff = review.first(a,b)
    if diff is None:
        return None
    p,tick = diff
    assert p==0 and len(a['points'])==len(b['points'])==1
    j = max(i for i,r in enumerate(b['requests']) if r['tick']<=tick)
    left,right = a['requests'][j],b['requests'][j]
    assert left['tick']==right['tick'] and all(left['choice'][k]==right['choice'][k] for k in ('f','key'))
    assert left['revision']['length']==right['revision']['length']
    return j,tick-left['tick']


def points(slot,files):
    assert slot==0
    files.update((Path(__file__),Path(games.__file__),Path(review.__file__)))
    _,active = load(files)
    for i,g in enumerate(active):
        p, = g['points']
        save = {r['tick']:(j,r) for j,r in enumerate(g['requests'])}
        assert len(save)==p['offers']==g['returns']+1
        yield i,p,save


def cases(files):
    with patch.multiple(capture,ROOT=ROOT,points=points):
        yield from capture.cases(0,files)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    start = games.baseline.cpu()
    with patch.multiple(capture,ROOT=ROOT,points=points):
        capture.capture(0)
    (ROOT/'capture_cpu.txt').write_text(str(games.baseline.cpu()-start)+'\n')
