"""Reissue decisions from the CL909 public archive and score transfer."""
import json
from pathlib import Path

import numpy as np

from . import radial_reach_repeat as repeat, radial_reach_drive_score as comparison
from .radial_reach_repeat import cpu, pins, read, p, drive, OUT
from . import radial_reach_score as score

REPORT = p.ROOT/'repeat.json'


def main():
    from scripts.experimental import tt1065_rotary_transfer as body
    data = read(OUT)
    assert all(repeat.digest(k) == h for k, h in data['pins'].items())
    files = {Path(__file__), Path(score.__file__), Path(comparison.__file__), OUT,
             *map(Path, data['pins']), Path('scripts/continual/return_opportunity_score.py'),
             Path('scripts/continual/rally_reuse_score.py')}
    records, bank, decoder = repeat.cases(files)
    rows = data['rows']
    assert len(records) == data['roster']
    assert data['heights'] == list(repeat.HEIGHTS) and data['dense'] == list(repeat.DENSE)
    arm = body.Arm()
    with np.load(repeat.study.SHIFT) as z:
        shift = z['shift']
    models = [p.Travel(), p.Travel()]
    checks = 0
    limits = np.asarray(data['limits'])
    for count, (r, case) in enumerate(zip(rows, records[:len(rows)], strict=True), 1):
        s, point, at, j, req, h = case
        assert (r['i'], r['at'], r['j']) == (int(s['index'][0]), at, j)
        assert r['length'] == req['revision']['length'] and r['forecast'] == req['choice']['f']
        assert r['origin'] == list(point['obs'][at][3][:5])
        tape = decoder(bank, np.asarray(r['forecast']), np.asarray(r['origin']), limits, req['revision'])
        np.testing.assert_array_equal(tape, r['raw_tapes'][0])
        before = dict(r)
        repeat.decide(before, models, arm, shift, limits)
        assert before == r
        checks += 2+(comparison.validate(r) or 2)
        if count == 12:
            assert checks == data['pilot']['checks']
    assert checks == data['checks']
    overall = {k: score.performance(rows, k, True) for k in drive.ROLES}
    out = dict(n=len(rows), roster=data['roster'], first=len(list(score.early(rows, 1))),
               five=len(list(score.early(rows, 5))), overall=overall,
               carry_vs={k: score.compare(rows, 'carry', k) for k in drive.ROLES},
               speed=score.errors(rows), checks=checks, pilot=data['pilot'], native_cpu=data['cpu'],
               dense={score.record(r): np.sum(r['dense'], axis=0).tolist() for r in rows if 'dense' in r},
               pins=pins(files), cpu=cpu())
    with REPORT.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(out['n'], out['overall']['carry']['base'], out['dense'], cpu())


if __name__ == '__main__':
    main()
