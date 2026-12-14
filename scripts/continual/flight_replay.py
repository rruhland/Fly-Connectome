"""Independent CL019 referee. Only for scoring forecasts after prediction."""
from pathlib import Path
from time import process_time
import json
import sys
import numpy as np

from .early_warning import FOLDERS, read, digest

ROOT = Path('artifacts/cl019_flight_memory')


def native():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as train, tt1432_long_cut as long
    play = long.P
    arena, _, _ = train.L.setup(0)
    arena.max_steps = 1000000
    rows, sources = [], {}
    with play.T.course(arena), train.X.Z.enabled(arena), play.S.C.NEAR.local.partner.enabled([]):
        for name in FOLDERS[2:]:
            root = Path('artifacts')/name/'online'
            for n, h in enumerate(read(root/'fixed.json')['files']):
                path = root/f'fixed-{n:02}.json.gz'
                assert digest(path) == h
                sources[str(path)] = h
                for j, p in enumerate(read(path)['points']):
                    at = 0
                    for k,w in enumerate(p['windows'][1:], 1):
                        assert w['t'] > at
                        play.cache._replay(arena, p, at, w['t'], play.R.O.advance)
                        at = w['t']
                        prev = np.asarray(arena.ball[:3]).copy()
                        assert prev[1] > -1.25
                        track = [prev.tolist()]
                        for tick in w['ticks']:
                            np.testing.assert_array_equal(tick['q'], arena.joints)
                            play.cache._replay(arena, p, at, at+1, play.R.O.advance)
                            at += 1
                            pos = np.asarray(arena.ball[:3]).copy()
                            track.append(pos.tolist())
                            if pos[1] <= -1.25:
                                frac = (-1.25-prev[1])/(pos[1]-prev[1])
                                x, _, z = prev + frac*(pos-prev)
                                t = (at-w['t']-1+frac)/60
                                impacts = [e for e in p['events'] if e['kind']=='contact'
                                           and w['t'] < e['step'] <= at]
                                rows.append(dict(file=str(path), point=j, leg=k, track=track,
                                                 target=[x,z,4*t], impacts=impacts))
                                break
                            prev = pos
                        else:
                            raise AssertionError((path, j, k))
    assert len(rows) == 36
    out = dict(rows=rows, inputs=sources, plan=digest(ROOT/'PROTOCOL.md'),
               code=digest(Path(__file__)), cpu=process_time()-start)
    (ROOT/'referee.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(len(rows), sum(bool(r['impacts']) for r in rows), out['cpu'])


if __name__ == '__main__':
    native()
