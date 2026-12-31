"""CL1964. Counterfactual wrist direction at a common front drive."""
from pathlib import Path
import sys
import numpy as np

from . import rally_rebuild_front_trial as trial
from .rally_rebuild_front_trial import ROOT, pins, read, compare, store, schedule

PLAN = ROOT/'NET.md'
LOCK = 'a8ae69a47f0044ee137e6b9a95f3d8f4676f048d774297783831a0b4c316dc05'
ANGLES = (0., .05, .10, .15, .20, -.05, -.10, -.15, -.20)
OUT = ROOT/'net.json.gz'


def run():
    from . import high_window_native as native, interior_contact_native as engine
    assert pins([PLAN])[str(PLAN)] == LOCK and not OUT.exists()
    files = {PLAN, Path(__file__), Path(trial.__file__), Path(native.__file__), Path(engine.__file__)}
    rows = []
    with engine.court(files) as (limits, deliver, _, checks):
        for panel in (909, 914):
            archive = ROOT/f'trial_{panel}.json.gz'
            prior = read(archive)
            assert pins(prior['pins']) == prior['pins']
            files.add(archive)
            earlier = {r['m']['uid']:r for r in prior['rows']}
            for m, p, s, origin, start in native.recovery(panel, files):
                if m['won'] or m['f'][1] <= 1.20:
                    continue
                r = earlier.pop(m['uid'])
                assert m == r['m'] and start == r['start']
                target = np.asarray(r['details']['target'])
                tapes = dict(base=np.array(r['branches'][0]['tape']))
                for change in ANGLES:
                    code = target.copy()
                    code[4] -= change*np.sign(code[0])
                    tapes[str(change)] = schedule(m, start, p, limits, code, 0)
                old = r['branches'][r['index']['receipt_zero']]
                np.testing.assert_array_equal(tapes['0.0'], old['tape'])
                row = compare(m, p, s, origin, start, tapes, r['details'], deliver)
                assert row['branches'][1] == old
                trial.report(row)
                rows.append(row)
            assert not earlier
        store(OUT, files, rows=rows, checks=len(checks), limits=limits.tolist())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
