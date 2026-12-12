from scripts.experimental import tt1720_fast_left as pressure
from scripts.experimental import tt1721_depth_priority as depth, tt1722_same_guides as guides
from scripts.experimental.tt19_view_full_game import digest_json
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_candidate_requires_both_change_measures_and_pace():
    old_bounce = dict(x=.20, depth=.70, pace=3.8, angle=0., rise=1.5)
    old_line = dict(x=.25, depth=.70, pace=3.5, angle=0., z=1.05)
    new_bounce = dict(old_bounce, x=-.20, depth=.38)
    new_line = dict(old_line, x=-.38, depth=.38, pace=3.4)
    assert pressure.eligible((old_bounce, old_line), (new_bounce, new_line), 3.4)
    assert not pressure.eligible((old_bounce, old_line), (new_bounce, new_line), 3.43)
    assert not pressure.eligible((old_bounce, old_line), (dict(new_bounce, depth=.65), new_line), 3.4)
    assert not pressure.eligible((old_bounce, old_line), (new_bounce, dict(new_line, depth=.65)), 3.4)


def test_archived_matched_pairs_satisfy_claimed_physical_gate():
    summary = _read(pressure.ROOT / 'summary.json')
    assert summary['protocol'] == _hash(pressure.ROOT / 'protocol.json')
    receipt = pressure.ROOT / 'paired.json.gz'
    assert summary['pairs'] == _hash(receipt)
    rows = _read(receipt)
    assert [(r['case']['launch'], r['case']['leg']) for r in rows] == list(pressure.CASES)
    assert summary['actual_joint'] == sum(r['actual_gate'] for r in rows)
    for row in rows:
        old, new = row['ordinary'], row['targeted']
        assert old['prefix'] == new['prefix']
        assert old['actions'] == new['actions']
        assert new['clearance']['penetration_samples'] == 0
        assert row['actual_gate'] == (row['selected'] and pressure.audit_actual(old, new))
        if not row['selected']:
            assert all(digest_json(old[k]) == digest_json(new[k]) for k in ('request', 'events', 'native', 'reply'))


def test_same_guides_control_reproduces_one_depth_result():
    def read(root):
        receipt = root / 'paired.json.gz'
        assert _hash(receipt) == _read(root / 'summary.json')['pairs']
        return {r['case']['launch']: r for r in _read(receipt)}

    prioritized, control = read(depth.ROOT), read(guides.ROOT)
    assert {i for i, r in prioritized.items() if r['actual_gate']} == {7204, 10825}
    assert {i for i, r in control.items() if r['actual_gate']} == {7204}
    for launch in (7204, 10825):
        left, right = prioritized[launch]['targeted'], control[launch]['targeted']
        assert left['prefix'] == right['prefix']
        assert left['actions'] == right['actions']
        assert bool(left['reply']) and bool(right['reply'])
        assert (left['reply'] == right['reply']) == (launch == 7204)
        assert pressure.audit_actual(prioritized[launch]['ordinary'], left)
