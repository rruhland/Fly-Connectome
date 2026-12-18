"""CL586. Reusable matched native starts across two rolling development panels."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import fresh_revision as first,rolling_mode as second,rolling_cuts as cuts
from .rolling_cuts import recorder,worker,digest,command

ROOT = Path('artifacts/cl586_paired_rosters')
PANELS = ((first,'online'),(second,'rolling'))


def points(slot,files):
    module,role = PANELS[slot//2]
    paths = [module.ROOT/role/k for k in ('live-0.json.gz','replay-0.json')]
    files.update(paths+[Path(__file__),ROOT/'PROTOCOL.md',Path(module.__file__),Path(cuts.__file__)])
    d,w = [worker._read(path) for path in paths]
    assert all(digest(k)==v for z in (d,w) for k,v in z['pins'].items())
    assert d['role']==role and len(d['games'])==24
    for i,(g,proofs) in enumerate(zip(d['games'],w['proofs'],strict=True)):
        if i%2!=slot%2:
            continue
        offset = 0
        assert g['complete'] and len(g['points'])==len(proofs)
        for early,proof in zip(g['points'][:-1],proofs[:-1],strict=True):
            assert early['reason']=='no_playable_feed' and not early['offers']
            assert early['opening_count']==early['closing_count']==proof['count']['closing']==0
            offset += len(early['obs'])
        p = g['points'][-1]
        assert p['reason']=='arm_fault' and p['opening_count']==0
        assert p['closing_count']==g['returns']==proofs[-1]['count']['closing']
        saved = {}
        for j,r in enumerate(g['requests']):
            local = dict(r,tick=r['tick']-offset)
            if 'recovery' in r:
                local['recovery'] -= offset
            saved[local['tick']] = j,local
        assert len(saved)==p['offers']==1+g['returns'] and min(saved)>0
        yield i,p,saved


def cases(slot,files):
    with patch.multiple(recorder,ROOT=ROOT,points=points):
        yield from recorder.cases(slot,files)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with patch.multiple(recorder,ROOT=ROOT,points=points):
        recorder.capture(int(sys.argv[1]))
