"""Post hoc TT1402 retention check on the two tuned TT1515 actions."""
from pathlib import Path
from time import process_time
import numpy as np

from . import tt1155_practice_archive as H

ROOT = Path('artifacts/tt1515_wrist_servo')
OLD = Path('artifacts/tt1402_prior_memory/protocol.json')
CUT = Path('artifacts/tt1473_unified_wings/protocol.json')
read = H.optics.read


def key(window):
    tick = window['ticks'][0]
    return tick['x'][:6]+tick['q'][:5]


def run():
    start = process_time()
    src = ROOT/'summary.json'
    rows = read(src)['rows']
    held = {r['launch'] for r in rows}
    releases = {r['release'] for r in rows}
    old = read(OLD)
    memory = []
    for name in old['training']:
        assert H.digest(name) == old['pins'][name]
        for pt in read(Path(name))['points']:
            if pt['card']['id'] in held or H.finger(pt['shot']) in releases:
                continue
            for w, credit in zip(pt['windows'], pt['credit'], strict=True):
                x = w['ticks'][0]['x']
                if x is not None and x[4] < -.85:
                    memory.append((key(w), credit['legal']))
    x, y = map(np.array, zip(*memory))
    votes = []
    for r, case in zip(rows, read(CUT)['rows'], strict=True):
        assert case['prefix'] == r['prefix']
        w = read(Path(case['f']))['points'][case['j']]['windows'][case['k']]
        d = np.linalg.norm((x-key(w))/old['scale'], axis=1)
        votes.append(int(y[np.argsort(d, kind='stable')[:5]].sum()))
    v = np.array([r['chosen_legal'][:3] for r in rows])
    protected = np.where(np.array(votes)[:, None] >= 3, v[:, :1], v)
    report = dict(pins=H.pins([Path(__file__), OLD, CUT, src, Path(H.__file__)]),
                  memory=len(memory), votes=votes, changed=sum(n < 3 for n in votes),
                  roles=['prior','protected_target','protected_servo'],
                  legal=protected.sum(0).tolist(), saved=(protected & ~v[:, :1]).sum(0).tolist(),
                  lost=(~protected & v[:, :1]).sum(0).tolist(), cpu=process_time()-start)
    H.write(ROOT/'retention.json', report)
    print(report)


if __name__ == '__main__':
    run()
