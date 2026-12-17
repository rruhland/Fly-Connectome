"""CL402. Capture previously earned incoming balls at the public receipt."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import offer_capture as base,early_intent as prior,rally_losses as bands
from .offer_capture import _read,_write,digest

ROOT = Path('artifacts/cl402_reach_window')


def points(slot,files):
    files.update((prior.FROZEN,Path(__file__),Path(prior.__file__),Path(bands.__file__),
                  Path(bands.plane.__file__),Path(bands.audit.__file__),Path(bands.audit.audit.__file__)))
    data = _read(prior.FROZEN)
    assert all(digest(k)==v for k,v in data['pins'].items())
    selected = []
    for i,g in enumerate(data['games']):
        p, = g['points']
        for row in list(bands.records(g))[1:]:
            if row['band'] not in ('low','both'):
                continue
            j = row['leg']
            t = g['requests'][j]['tick']
            start = g['requests'][j-1]['recovery']
            obs = p['obs']
            paid, = [k for k in range(start,t+1) if obs[k][0]]
            first = next(k for k in range(paid,t+1) if obs[k][1] and obs[k][1][4]<-.85)
            d = p['placements']['delivered'][j]
            sep = bands.audit.audit.separation(p,'table',d['near_bounce'])
            y = row['projection'].copy()
            y[2] += sep['time']-paid/60.
            assert start<=paid<=first<=t
            meta = dict(id=row['start'],leg=j,legal=row['legal'],contact=row['contact'],
                        paid=paid,first=first-paid,cue=t-paid,y=y)
            selected.append((i,p,{paid:(j,meta)}))
    assert len(selected)==9
    yield from selected[slot::4]


def cases(slot,files):
    with patch.multiple(base,ROOT=ROOT,points=points):
        yield from base.cases(slot,files)


if __name__=='__main__':
    with patch.multiple(base,ROOT=ROOT,points=points):
        base.capture(int(sys.argv[1]))
