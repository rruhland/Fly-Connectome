from scripts.experimental import tt424_support_dropout as t, tt424_dropout_report as report


def test_teacher_retention_uses_real_powered_reply_after_withdrawal_only():
    c={'prior_actual_paid':False}
    a=dict(actual_powered=True,actual_paid=True,pulse_changed_clocks=[2],physical_contact_after_withdrawal=True)
    assert report.credit(c,a)
    assert not report.credit(c,dict(a,physical_contact_after_withdrawal=False))
    assert not report.credit(c,dict(a,actual_powered=False))
    assert not report.credit(c,dict(a,pulse_changed_clocks=[]))
    assert not report.credit(dict(prior_actual_paid=True),a)


def test_sealed_cases_follow_material_autonomous_motion():
    p=t.seal()
    seen=set()
    for c in p['cases']:
        assert c['id'] not in seen
        seen.add(c['id'])
        assert c['previous_supported_clocks']>=2 and c['previous_changed_clocks']>=1
        assert c['distance']>1.85 and c['teachable'] and t.TEACHABLE_Y[0]<c['packet'][1]<t.TEACHABLE_Y[1]
