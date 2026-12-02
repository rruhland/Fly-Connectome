from scripts.experimental import tt267_wing_curriculum as protocol, tt267_credit_audit as ledger
from scripts.experimental.tt4_transfer_trial import _read


def test_teaching_changes_only_role_requests_and_keeps_all_native_alternatives():
    p = _read(protocol.PLAN)
    assert set(c['id'] for c in p['practice']).isdisjoint(c['id'] for c in p['assessment'])
    assert all('teacher_phase' not in c and 'commission_sector' not in c for c in p['assessment'])
    for c in p['practice']:
        first = protocol.teaching_portfolio(c,0)
        assert first == protocol.teaching_portfolio(c,0)
        assert len(first) == len(set(o['sector'] for o in first)) == 5
        assert first[0]['sector'] == protocol.role_first(c['teacher_phase'])
        if c['teacher_phase'].startswith('edge-'):
            x = first[0]['target'][0]
            assert .17 <= abs(x) <= .275
            assert (x>0) == c['teacher_phase'].endswith('right')
        assert protocol.teaching_portfolio(c,2) != protocol.teaching_portfolio(c,1)


def test_only_real_paid_wing_receipts_label_new_fragments():
    returned = dict(selected_sector='right', near_landed=True,leg=0)
    missed = dict(selected_sector='left',near_landed=False,leg=1)
    row = dict(placements={'delivered':[returned,missed]}, score={'learner':1})
    result = ledger.count_paid_fragments(dict(cards=[{'id':13}],rows=[row]),55,56,
                                         ["('live', 55, 1)", "('live', 56, 1)", "('live', 56, 1)"])
    assert result['earned_by_selected_sector'] == {'right':1}
    assert result['rows_by_selected_sector'] == {'right':2}
    assert result['old_rows'] == 1
