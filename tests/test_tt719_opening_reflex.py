from scripts.experimental import tt719_opening_reflex as T


def test_accounting_keeps_both_gains_and_losses():
    def outcome(stock, drive, reflex, flag):
        return dict(case=dict(paid=stock), base=dict(legal=drive),
                    reflex=dict(legal=reflex), rim=flag, cpu=1.)
    a = T.stats([outcome(True, False, True, True),
                 outcome(False, True, False, True),
                 outcome(True, True, True, False)])
    assert a['saves'] == a['losses'] == 1
    assert a['stock'] == a['drive'] == a['reflex'] == 2
    assert a['flagged'] == 2 and a['flagged_legal'] == [1, 1, 1]
