import numpy as np

from scripts.experimental import tt1640_signed_partner as audit
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_wing_clipping_keeps_exact_crossings_and_separate_visits():
    path = np.zeros((5, 7))
    path[:, 0] = [0., .1, .2, .3, .4]
    path[:, 1] = [-.3, -.5, -.3, -.5, -.3]
    path[:, 2] = [-1., -1.1, -1.2, -1.3, -1.4]
    sections = list(audit.wing_paths(path, -1))
    assert len(sections) == 2
    np.testing.assert_allclose(sections[0][:, 0], [.05, .1, .15])
    np.testing.assert_allclose(sections[1][:, 0], [.25, .3, .35])
    for section in sections:
        np.testing.assert_allclose(section[:, 1], [-.4, -.5, -.4])
    assert list(audit.wing_paths(path, 1)) == []
    np.testing.assert_allclose(audit.target_crossing(path, -1.25)[:3], [.25, -.4, -1.25])
    assert audit.target_crossing(path, -1.5) is None


def test_receipts_distinguish_reachable_wings_from_legal_returns():
    report = _read(audit.ROOT / 'summary.json')
    receipt = audit.ROOT / 'receipts.json.gz'
    assert _hash(receipt) == report['receipts']
    rows = _read(receipt)
    assert len(rows) == report['physical_replies'] == 108
    assert report['awards'] == 109
    assert [r['launch'] for r in report['failures']] == [3201]
    assert report['max_endpoint_error_m'] < 1e-8
    outcomes = [(0, 6, 1), (7, 6, 6)]
    for (wing, sign), counts in zip(audit.WINGS.items(), outcomes, strict=True):
        actual = audit.wing_summary(rows, wing, sign)
        assert actual == report['wings'][wing]['all']
        assert (actual['timed'], actual['touches'], actual['legal_contacts']) == counts
        assert all(sign * r['timed_wings'][wing]['state'][1] >= audit.WIDE - 1e-10
                   for r in rows if r['timed_wings'][wing])
    space = report['spatial']['3d_all']
    assert (space['one_cell_per_ball'], space['union'], space['supported']) == (29, 33, 83)
    assert report['defense']['timed_receiving_patches'] == [0, 0]
    assert report['defense']['before'] == report['defense']['after'] == 3
