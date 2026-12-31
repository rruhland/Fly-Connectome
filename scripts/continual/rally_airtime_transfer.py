"""CL1957. Locked opening tilt scale on the next development panel."""
from pathlib import Path
import sys
import json

import numpy as np

from . import rally_airtime_score as screen
from .rally_airtime_fit import ROOT, trial, paths, native, source
from .rally_airtime_score import fit

PLAN = ROOT/'TRANSFER.md'
LOCK = '6881d647b36519c15d5ca003d676ff97562e85a9d2ad137ba70776fdedc215c8'
TRANSFER = ROOT/'transfer.json.gz'
CHOSEN = 's26v50'


def use(j, length):
    return j == 0 and length > 4


def action(r):
    return CHOSEN if use(r['j'], r['revision']['length']) else 'base'


def checks(rows):
    direction = (0., -1., 1.)
    d = {}
    for j, split in enumerate(('opening', 'next')):
        group = [r for r in rows if r['j'] == j]
        d[split] = dict(base=screen.summary(group, lambda r: 'base', direction),
                        learned=screen.summary(group, action, direction),
                        unguarded=screen.summary(group, lambda r: CHOSEN, direction))
    v = d['opening']['learned']
    passed = bool(v['changed'] >= len(rows)/4 and not sum(v['lost']) and
                  v['intended'] >= v['shared']*.7 and v['projected'][2] >= .05)
    return dict(metrics=d, passed=passed)


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert source.digest(PLAN) == LOCK and not TRANSFER.exists()
    record = json.loads(screen.REPORT.read_bytes())
    assert record['top'] == CHOSEN and all(source.digest(k) == v for k, v in record['pins'].items())
    files = {PLAN, screen.REPORT, Path(__file__), *map(Path, record['pins'])}
    rows = []
    arm, shift, bank = body.Arm(), np.load(paths.SHIFT)['shift'], (*source.bank(), None)
    with paths.court(files) as data:
        env = native.Court(data, files)
        for i, case in trial.cases(914, files):
            s, p, tick, j, r, h = case
            ref, f = np.array(h['ref'][:5]), np.array(r['choice']['f'])
            clock, tapes = trial.commands(arm, shift, bank, env.limits, ref, f, r['revision'])
            motor = fit.adjust(arm, shift, bank, f, ref, env.limits)
            learned = fit.write(motor, tapes[0], env.limits[0], fit.SIZES[CHOSEN])
            branches = env.trials(s, np.stack((tapes[0], learned)))
            n = min(46, len(p['actions'])-tick, r.get('recovery', tick+46)-tick)
            rows.append(dict(i=i, j=j, at=tick, uid=p['card']['id'], f=f.tolist(), ref=ref.tolist(),
                             revision=r['revision'], clock=clock, checked=n,
                             branches={'base': branches[0], CHOSEN: branches[1]}))
        games = source.read(source.HISTORY[914])['games']
        assert len(rows) == 48
        totals = screen.verify(rows, env.limits, games, arm, shift, bank)
        result = checks(rows)
        paths.save(TRANSFER, files, rows=rows, limits=env.limits.tolist(), totals=totals, **result)
        print(result['passed'], totals, paths.cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
