"""CL1868. Post-screen diagnosis of touched losses, unavailable to the actor."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import return_opportunity_score as score
from .return_opportunity import ROOT, OUT, RESULT, ROLES, KINDS

REPORT = ROOT/'diagnosis.json'


def departures(rows):
    if not rows:
        return dict(n=0)
    assert all(r['hits'][0][0] and r['exit'][0][1] == 1 for r in rows)
    radial = 1000.*np.asarray([r['exit'][0][8] for r in rows])
    forward = np.asarray([r['exit'][0][3] for r in rows])
    result = dict(n=len(rows), changed=sum(bool(r['details']) for r in rows),
                  radius_mm=np.percentile(radial, [0, 25, 50, 75, 100]).tolist(),
                  outer_six=int((radial >= 70.).sum()), nonpositive=int((forward <= 0.).sum()),
                  median_forward=float(np.median(forward)))
    for kind in KINDS:
        roles = [k for k in ROLES if k.startswith(kind+'_')]
        by_role = {name: score.steering(rows, name) for name in roles}
        result[kind] = dict(
            by_role=by_role,
            touched_pairs=sum(s['paired_exits'] for s in by_role.values()),
            angle_follows=sum(s.get('normal_follows', 0) for s in by_role.values()),
            velocity_follows=sum(s.get('exit_follows', 0) for s in by_role.values()),
            dropped_touch=sum(not r['hits'][0][r['index'][name]] for name in roles for r in rows),
            switched_forward=sum(any(r['exit'][r['index'][name]][1] == 1 and
                                     r['exit'][r['index'][name]][3] > 0. for name in roles)
                                 for r in rows if r['exit'][0][3] <= 0.))
    return result


def diagnosis(rows):
    misses = [r for r in rows if not r['hits'][0][0]]
    legal = [r for r in rows if r['wins'][0][0]]
    failures = [r for r in rows if r['hits'][0][0] and not r['wins'][0][0]]
    assert len(rows) == len(legal)+len(failures)+len(misses)
    return dict(misses=len(misses), created_touch=[score.record(r) for r in misses if any(r['hits'][0])],
                created_legal=[score.record(r) for r in misses if any(r['wins'][0])],
                touched_loss=departures(failures), legal=departures(legal),
                all_legal=sum(all(r['wins'][0]) for r in rows), all_failed=sum(not any(r['wins'][0]) for r in rows))


def main():
    files = [Path(__file__), OUT, RESULT, Path(score.__file__), Path('scripts/experimental/tt29_rally_rollout.cpp')]
    result = json.loads(RESULT.read_text())
    assert all(score.digest(k) == v for k, v in result['pins'].items())
    details = diagnosis(score.read(OUT)['rows'])
    with REPORT.open('x') as f:
        json.dump(dict(**details, pins=score.pins(files), cpu=process_time()), f, indent=2, allow_nan=False)
        f.write('\n')
    for key in ('legal', 'touched_loss'):
        item = details[key]
        print(key, {k: v for k, v in item.items() if k not in KINDS})
        for kind in KINDS:
            print(kind, {k: v for k, v in item[kind].items() if k != 'by_role'})
    print(process_time())


if __name__ == '__main__':
    main()
