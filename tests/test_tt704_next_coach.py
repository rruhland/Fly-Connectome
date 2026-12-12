from scripts.experimental import tt704_report as R


def test_enrollment_uses_first_control_only_in_affected_games():
    assert R.M.select([True]*4)==[]
    assert R.M.select([False,True,False,True])==[0,1,2]
    assert R.M.select([False]*4)==list(range(4))


def test_control_losses_and_previous_winner_have_separate_credit():
    rows = [dict(stock=False,previous=False,current=True)]*18
    rows += [dict(stock=False,previous=True,current=False)]*4
    rows += [dict(stock=True,previous=None,current=True)]*14
    z = R.count(rows+[dict(stock=True,previous=False,current=False)])
    assert z["advance"] and z["saved"]==18 and z["lost"]==1
    assert z["only_current"]==18 and z["only_previous"]==4 and not z["kept_previous"]
