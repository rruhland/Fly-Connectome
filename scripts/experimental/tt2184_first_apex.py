"""Recover actual first rise even if the flight earned no award."""
from pathlib import Path
from unittest.mock import patch
from statistics import mean
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2183_cold_rebound as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2184_first_apex')
X,E = B.X,B.E
ROLES = (*E.ROLES,'cold')


def replay(w,t):
    w.reset(t['seed'])
    a = w.arena
    heights = []
    original = a._contacts
    def record(incoming):
        original(incoming)
        if a.contacts==1:
            heights.append(float(a.ball[2]))
    with patch.object(a,'_contacts',record):
        for u in t['actions']:
            if w.step(u) or a.contacts>1:
                break
    p = w.record()
    assert p['physics']==t['physics'] and p['actions']==t['actions'][:p['ticks']]
    assert p['events']==t['events'][:len(p['events'])]
    start = next(e for e in p['events'] if e['kind']=='contact')
    rise = max(heights)-start['impact'][2]
    assert heights[-1]<max(heights)
    award = next((e for e in p['events'] if e['kind']=='bounce' and e['index']==1),None)
    if award:
        assert abs(rise-award['rise'])<1.e-10
    return dict(rise_mm=rise*1000,awarded=bool(award),ticks=p['ticks'])


def run(slot):
    ROOT.mkdir()
    files = [Path(__file__),X.ROOT/'summary.json',B.ROOT/'summary.json',X.PLAN,B.PLAN,Path(E.D.__file__)]
    rows = []
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(int(slot)) as (venue,hw),E.B.board.builder(E.B.SPEC),
          patch.object(E.D,'PROFILES',X.PROFILES)):
        for seed,k in X.JOBS:
            w = E.D.make_world(k,view='wrist')
            try:
                E.A.X.U.configure(w,venue)
                for role in ROLES:
                    path = (B if role=='cold' else X).ROOT/f'{k}-{role}.json.gz'
                    files.append(path)
                    t = _read(path)['trial']
                    assert t['seed']==seed
                    rows.append(dict(key=k,role=role,**replay(w,t)))
            finally:
                w.close()
    stats = {}
    for role in ROLES:
        trials = [r for r in rows if r['role']==role]
        stats[role] = dict(awards=sum(r['awarded'] for r in trials),
            mae=mean(abs(r['rise_mm']-120.) for r in trials))
    _write(ROOT/'summary.json',dict(pins={str(f):_hash(f) for f in files},rows=rows,stats=stats))
    print(stats)


if __name__=='__main__':
    run(sys.argv[1])
