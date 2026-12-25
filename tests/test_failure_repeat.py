from scripts.continual import failure_repeat_score as study


def test_fork_shares_past_but_discards_its_own_outcomes():
    branches = study.run.branches()
    edge = dict(wrist=0.,side=None)
    def trial(j,y):
        result = {}
        for role,m in branches.items():
            cue = m.read([edge]*j,0.)
            result[role] = cue['estimate']
            m.update(cue,dict(adjusted=y if role=='filter' else -99.),[0.])
        return result
    assert trial(0,1.)==dict(filter=0.,omit=0.)
    assert trial(1,4.)==dict(filter=1.,omit=0.)
    b = trial(2,None)
    assert b['omit']==1. and 3.<b['filter']<4.
    assert trial(3,2.)==dict(filter=b['filter'],omit=b['filter'])


def test_new_roster_and_regrade():
    seeds = {case[0]['seed'] for g in range(4) for case,*_ in study.run.offers(g)}
    assert seeds==set(range(99501,99553))
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    assert d['parts']['next']['scores']['filter']['n']==16
    for a,b in zip(d['groups']['filter'],d['groups']['omit'],strict=True):
        assert a['seed']==b['seed']
        if a['offer']==0:
            assert a['estimate']==b['estimate'] and a['active']==b['active']
