import copy

import pytest

from scripts.continual import live_score as audit, crossed_score as cross


def test_cameras_and_stand_positions():
    assert audit.geometry()


def test_opening_matches_require_the_same_ball():
    p = audit._read(audit.ROOT/'all/direct/fixed-00.json.gz')
    g = copy.deepcopy(p)
    g['points'][0]['placements']['delivered'][0]['far_contact']['ball'][0] += .01
    with pytest.raises(AssertionError):
        audit.check_opening(p,g)


def test_earlier_contact_is_the_last_matched_command():
    a = audit._read(audit.ROOT/'all/direct/fixed-00.json.gz')['points'][0]
    b = copy.deepcopy(a)
    ix = a['placements']['delivered'][0]['near_contact']['step']
    b['actions'][ix][0] += .5
    assert cross.compare(a,b)['same']
    b['actions'][ix-1][0] += .5
    assert not cross.compare(a,b)['same']


def test_extension_and_promotion_differ():
    roles = audit._read(audit.ROOT/'results.json')['roles']
    assert audit.decision(roles)==dict(stand=False,all=True)
    roles['all']['stats']['zeros'] += 1
    assert not audit.decision(roles)['all']
    roles['all']['pilot'][0][0] = 2
    with pytest.raises(AssertionError):
        audit.decision(roles)


def test_common_winner_does_not_justify_adaptation():
    def row(a,b):
        return dict(won=[a,b],same=True)
    r = dict(clamp=row(True,False),stand=row(False,True),
             ordinary=row(True,False),learned=row(False,True))
    assert cross.assess([r]*4)['adapt']
    assert not cross.assess([r]*3)['adapt']
    r['clamp'] = row(False,True)
    assert not cross.assess([r]*4)['adapt']


def test_scores_match_native_receipts():
    assert audit.report()==audit._read(audit.ROOT/'results.json')
    assert cross.report()==audit._read(cross.ROOT/'results.json')


def test_native_witness_covers_every_game():
    for role in (*audit.ROLES,'clamp_all'):
        folder = cross.ROOT if role=='clamp_all' else audit.ROOT/role
        w = audit._read(folder/'witness.json')
        summary = audit._read(folder/'direct/fixed.json')
        assert w['checker']==audit.digest('scripts/continual/live_witness.py')
        assert w['replay']==audit.digest('scripts/experimental/tt1188_switch_witness.py')
        assert w['source']==audit.digest(folder/'direct/fixed.json')
        assert {p['i'] for p in w['points']}==set(range(12))
        for p in w['points']:
            assert p['source']==summary['files'][p['i']]
        assert sum(p['stats']['near'] for p in w['points'])==summary['stats']['total']
        assert sum(p['steps'] for p in w['points'])==w['steps']
