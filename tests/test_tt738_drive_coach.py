from scripts.experimental import tt738_drive_coach as C


def test_first_and_terminal_are_unique_on_zero_score():
    def row(first,paid):
        return dict(first=first,case=dict(paid=paid))
    a,b,c,d = row(True,False),row(True,True),row(False,True),row(False,False)
    assert C.groups([a,b,c,d])==[a,b,d]


def test_all_earned_trajectories_start_on_the_original_packet():
    p = C.check()
    rows = C.material()
    for t in sum(p['jobs'],[]):
        v = C._read(C.path(t['i']))
        assert v['history'][:15]==rows[t['i']]['history'][:15]
        assert v['replay']['commands']==C.digest_json(v['tape'])
        assert v['case']==t['case']
        assert 1<=len(v['tape'])<=20
