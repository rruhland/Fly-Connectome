from scripts.continual import optical_servo_score as audit


def test_increasing_evidence_requires_distinct_improvement():
    def panel():
        return {k:dict(groups=[6,6],target=12) if k=='online' else
                dict(groups=[3,3],target=6) for k in audit.ROLES}
    groups = [panel(),panel()]
    assert all(audit.criteria(groups).values())
    groups[0]['last']['target'] = 12
    assert not audit.criteria(groups)['continued']
    groups[1]['reset']['groups'] = [6,0]
    assert not audit.criteria(groups)['vs_reset']


def test_live_action_and_history_replay():
    assert audit.report()==audit._read(audit.ROOT/'results.json')


def test_render_profile_accounting():
    from scripts.continual import optical_servo_profile as profile
    result = profile.report()
    assert result['loop']['n']==result['remainder']['n']==244
    assert result['render']['n']==122
