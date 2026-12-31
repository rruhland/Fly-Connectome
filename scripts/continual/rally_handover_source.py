"""CL1980. Historical paired starts for the public coverage study."""
from pathlib import Path
import json
import sys

import numpy as np

from . import high_window_native as native, rally_extension_court as env
from . import rally_extension_confirm as confirmation, rally_canopy_pilot as high
from .rally_extension_court import PRACTICE, CUTS, read, pins, cpu, store, source

ROOT = Path('artifacts/cl1980_rally_handover')
PLAN = ROOT/'PROTOCOL.md'
LOCK = 'ea4e108a6db1e692f99dc10d860907b981034c9b83d1ab336365d838f87cf85e'


def positions(panel):
    return ROOT/('positions_%d.npz'%panel)


def proof(panel):
    return ROOT/('capture_%d.json'%panel)


def build(panel):
    assert panel in (909, 914) and pins([PLAN])[str(PLAN)] == LOCK
    target = positions(panel)
    assert not target.exists() and not proof(panel).exists()
    files = {PLAN, Path(__file__), Path(native.__file__), Path(native.paths.__file__),
             Path(env.__file__), Path(source.__file__)}
    entries = []
    for m, p, s, begin, start in native.recovery(panel, files):
        for n, state in enumerate((begin, s)):
            entries.append(dict(index=[m['i'], m['j'], n],
                                **{k:state[k] for k in ('state', 'q', 'prev', 'ref', 'received', 'latch')}))
    with target.open('xb') as stream:
        np.savez_compressed(stream, **{k:np.stack([r[k] for r in entries]) for k in entries[0]})
    files.add(target)
    proof(panel).write_text(json.dumps(dict(n=len(entries), pins=pins(files), cpu=cpu()), indent=2)+'\n')
    print(panel, len(entries), cpu())


def metadata(panel, i, j, p, start, t, req):
    credit = next(k for k in range(start, t+1) if p['obs'][k][0])
    first = next(k for k in range(credit, t+1) if p['obs'][k][1] and p['obs'][k][1][4] < -.85)
    assert start+4 < credit
    return dict(panel=panel, i=i, j=j, t=t, uid=p['card']['id'], credit=credit, first=first, f=req['choice']['f'],
                revision=req['revision'], won=p['placements']['delivered'][j]['near_landed'])


def cases(panel, files):
    assert pins([PLAN])[str(PLAN)] == LOCK
    files.update([Path(__file__), Path(high.__file__), Path(env.__file__), PLAN])
    if panel == 1102:
        files.add(Path(confirmation.__file__))
        yield from confirmation.cases(files)
        return
    if panel == 1970:
        from . import rival_endpoint_capture as recent
        files.add(Path(recent.__file__))
        for begin, s, p, t, trial, _ in recent.cases(files):
            start = trial['start']
            m = metadata(panel, trial['i'], trial['j'], p, start, t, trial['r'])
            yield m, p, start, dict(estimate=trial['trial']['guess']), begin, s
        return
    log = json.loads(proof(panel).read_bytes())
    assert pins(log['pins']) == log['pins']
    path = high.early.IMAGES.with_name('camera-%d.json.gz'%panel)
    files.update([path, proof(panel), env.archive(panel), *map(Path, log['pins'])])
    camera = read(path)['games']
    with np.load(positions(panel)) as z:
        states = {tuple(row):dict(zip(z.files, values, strict=True))
                  for row, values in zip(z['index'], zip(*map(z.get, z.files), strict=True), strict=True)}
    for i, game in enumerate(read(env.archive(panel))['games']):
        p, = game['points']
        for j, r in enumerate(game['requests'][1:], 1):
            start = game['requests'][j-1]['recovery']+4
            m = metadata(panel, i, j, p, start, r['tick'], r)
            image = camera[i]['rows'][j-1]
            assert start == image['start'] and m['t'] == image['end']
            public = dict(ball=image['ball'][:5], blade=image['blade'][:3]+[None, None])
            assert public['ball'] == [o[1] for o in p['obs'][start:start+5]]
            yield m, p, start, public, states.pop((i, j, 0)), states.pop((i, j, 1))
    assert not states


if __name__ == '__main__':
    sys.setrecursionlimit(6800)
    build(int(sys.argv[1]))
