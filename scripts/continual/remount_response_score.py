"""CL1749. Reconstruct every preparation and movement under remounts."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import posture_play_score as stable, remount_response as active
from .posture_play_score import check, study, src
from .plant_switch_score import sim, old, stop, gap, baseline, repeat, audit, roster
from .remount_response import absolute


def certify(g, mode, rows, rec, clock, driver):
    assert rec['curves'] == active.curves(g)
    assert src.pins(list(map(Path, rec['pins']))) == rec['pins']
    with sim.config(), sim.active.config(), roster.config():
        for r, frames, ref, j in zip(rows, rec['receipts'], clock, gap.OFFERS, strict=True):
            old.check_age(frames, ref, active.AGE[g])
            assert r['seed'] == active.FIRST+9*g+j and r['offer'] == j
            assert r['angle'] == active.ANGLES[g][int(j in (2, 3))]
            stop.timing.verify(r, frames, gap.clock(g))
            if j == 8:
                assert not any(t['started'] for t in r['trace'])
            assert tuple(map(len, (r['warm'], r['idle'], r['prefix']['prep'], r['trace']))) == (
                int(j == 0), 10, 60, 75)
        proof = dict(removed=baseline.masks(rows, rec['log'], g))
    proof.update(reissued=repeat.replay(rows, g, mode, driver.condition))
    with patch.object(audit, 'REPLAY', check.replay_script(g)):
        proof.update(actuator=audit.receipts(rows, roster.alternate(g)))
        ends = stop.settle(rows, roster.alternate(g))
    return proof, ends


def block(g):
    original, attribution = check.compare, stable.audit

    def preparation(rows, mode):
        return absolute.audit(rows, 'grip') if mode == 'absolute' else attribution(rows, mode)

    def compare(group, batch, ends):
        items = original(group, batch, ends)
        for item in items:
            j = item['offer']
            item['slow'] = group//2 == int(group in (1, 2) and j in (2, 3))
            item['angle'] = active.angle(group, j)
        return items

    with patch.object(check, 'compare', compare), patch.object(stable, 'audit', preparation):
        stable.block(g, active.Driver(), certify)


def finish():
    driver = active.Driver()
    study.finalize(driver)
    files = [driver.ROOT/f'check-{g}.json' for g in range(4)]
    rows = [r for f in files for r in json.loads(f.read_bytes())['rows'] if r['level']]
    parts = {}
    for key, indices in [('new', (2, 3)), ('restored', (4, 5)), ('transition', (2, 4))]:
        part = [r for r in rows if r['offer'] in indices]
        assert len(part) == 8
        parts[key] = study.summarize(part, driver.MODES)
    with (driver.ROOT/'phases.json').open('x') as f:
        json.dump(dict(phases=parts, pins=src.pins([*files, Path(__file__), Path(study.__file__)])),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    block(int(sys.argv[1])) if len(sys.argv) > 1 else finish()
