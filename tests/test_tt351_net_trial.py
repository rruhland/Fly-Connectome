from pathlib import Path

from scripts.experimental import tt351_net_near as k
from scripts.experimental import tt351_net_trial as s
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_scope_preserves_real_forecaster_source_and_prefix_net_state():
    assert _hash(k.cont.CPP)==k.cont.REVIEWED
    for continuation in (False,True):
        source=k.source(continuation)
        assert k.RELAXED in source
        assert 'side == 1 && struck && !landed && geom == net' in source
        assert 'if (y <= 0. || !net_crossed)' in source
        if continuation:
            assert 'net_touched = keep.net_touched' in source
            assert 'keep.net_touched = net_touched' in source


def test_offline_rule_changes_outcome_qualification_but_not_predicted_contacts():
    d=_read(s.FACTOR)
    assert d['protocol_sha256']==_hash(s.PLAN) and d['purely_offline_isolated_truth_factors']
    rows=[z for a in d['effect'] for z in a['old_before_after_legal_and_touch']]
    assert all(before_contact==after_contact for _,_,_,before_contact,after_contact in rows)
    assert sum(not before and after for _,before,after,_,_ in rows)==5
    assert all(not before and not after for role,before,after,_,_ in rows if role=='public')


def test_known_pairs_have_unchanged_actual_received_ball_and_held_not_opened():
    p=s.seal();a=_read(s.KNOWN)
    assert a['protocol']==_hash(s.PLAN) and a['complete'] and not a['open_full_held']
    assert [r['id'] for r in a['rows']]==[6723,7847,3982]
    assert not (s.ROOT/'held-results.json').exists()
    for row,c in zip(a['rows'],p['known'],strict=True):
        assert row['id']==c['id'] and row['exact_prefix'] and row['complete_events_equal']
        assert row['first_actual_changed'] is None and row['slates'][0]==row['slates'][1]
        assert all(o['matched'] for o in row['target'])
        for role in ('stock','enabled'):
            f=s.ROOT/f"{row['id']}-{role}.json.gz"
            assert _hash(f)==row['tapes'][role]
