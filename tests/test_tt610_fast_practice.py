from scripts.experimental.tt610_report import metrics


def test_summary_keeps_unresolved_and_perfect_target_distinct_from_motor_parity():
    rows = [dict(paid=p,live=dict(legal=v,exact_through_hit=h,cpu=1.)) for p,v,h in
            [(True,1.,True),(True,1.,False),(False,None,None),(False,1.,False),(True,0.,True)]]
    assert metrics(rows,"live")==dict(n=5,correct=2,false_win=1,false_loss=1,unresolved=1,
                                     matched_commands_through_contact=2,contacts=4,cpu=5.)
