from itertools import product
import json
import math
import subprocess

from scripts.continual import write_authority as audit


def test_ceiling_matches_corners_using_original_fractional_effects():
    # Signed taps, a partial final read and a pending downward movement.
    request = dict(h=2.17, weights=[[.1, -.3, .2], [0., .25, .5], [-.2, .4, .1]],
                   pending=[.1, -.13])
    columns = json.loads(subprocess.check_output(['node', '-e', """
        const {effects}=require('./scripts/continual/joint_moments.cjs');
        const {body}=require('./scripts/continual/action_identity.cjs');
        const {ready,degrees}=require('./scripts/continual/delayed_contacts.cjs');
        const {h,weights}=JSON.parse(process.argv[1]);
        const v=body(ready).tangent[2].slice(1,4).map(x=>x*30/degrees);
        const columns=[];
        for(let k=0;k<h;k++) weights.forEach((w,i)=>columns.push(effects(w,h-k)[1]*v[i]));
        console.log(JSON.stringify(columns));
    """, json.dumps(request)], cwd=audit.ROOT))
    best = max(sum(u*c for u, c in zip(corner, columns)) for corner in
               product((-8*audit.STEP, 8*audit.STEP), repeat=len(columns)))
    assert math.isclose(audit.speed_ceiling(request), best-.13, abs_tol=1.e-12)


def test_archive_and_nominal_delay_subsets():
    report = audit.audit()
    assert report == json.loads((audit.ARCHIVE / 'authority.json').read_text())
    group = report['groups']['online']
    assert group['all']['reads'] == 427
    assert group['all']['above_ceiling'] == 325
    assert group['all']['clipped'] == 312
    forecast, actual = group['forecast_before_onset'], group['impact_before_onset']
    assert (forecast['reads'], forecast['eight_count'], forecast['reversed']) == (56, 55, 28)
    assert (actual['reads'], actual['eight_count'], actual['reversed']) == (51, 50, 21)
    assert forecast['new_disturbance'] == actual['new_disturbance'] == 0
