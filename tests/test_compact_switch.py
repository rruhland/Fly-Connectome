import numpy as np
from scripts.continual import switch_report as report

s = report.study


def test_all_verified_cl017_receipts():
    d = report.report()
    assert d == report.read(s.ROOT/'results.json')
    assert d['updates'] and not d['advance']
    for k,p in d['panels'].items():
        assert p['roles']['ramp']['tens'] == p['roles']['three']['tens'] == 4
        assert p['roles']['ramp']['survivors'] == 4
        assert p['advantage'] == 1
        assert p['roles']['ramp']['errors'] == p['roles']['static']['errors']
        assert all(x['static'] is not None for x in d['first_differences'][k])


def test_aggregate_counts_consecutive_only_and_does_not_treat_drops_as_censored():
    inputs = [dict(count=s.base.consecutive([1,2,4,5]), score=4, reason='drop',
                   rise_mm=130., clearance_mm=4.),
              dict(count=0, reason=None, score=3, rise_mm=None, clearance_mm=3.)]
    z = report.stats(inputs)
    assert z['counts'] == [2,0] and z['zeros'] == z['survivors'] == 1
    assert z['mae'] is None and z['clearance_mm'] == 3.


def test_changed_physics_hidden_from_public_stream_and_prefix_matched():
    for i, (seed, physics) in enumerate(report.read(s.PLAN)['jobs']):
        native = report.read(s.ROOT/f'native-{i}-ramp.json.gz')
        changed = report.read(s.ROOT/f'shift-{i}-ramp.json.gz')
        assert native['trial']['events'][0] == changed['trial']['events'][0]
        assert native['trial']['seed'] == changed['trial']['seed'] == seed
        assert native['history'][0] == changed['history'][0]
        for row in changed['history']:
            q, ref, sight = row
            assert len(q) == len(ref) == 6
            assert sight is None or np.isfinite(sight).all() and len(sight) == 3
        assert all(changed['trial']['physics'][k] == v for k,v in physics.items())
