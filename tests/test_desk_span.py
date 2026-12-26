from scripts.continual import desk_span as study, desk_span_score as check


def test_exposure_law_and_restoration():
    for g in range(4):
        levels = [study.level(g, j) for j in range(4)]
        assert set(levels) == {.46, .69}
        assert levels[0] == levels[3] and levels[1] == levels[2] and levels[0] != levels[1]
        with study.config('constant'):
            assert study.job.level(g, 8) is None
            assert all(study.job.level(g, j)==.62 for j in range(4))
        with study.config('instant'):
            assert study.job.level(g, 8) is None
            assert [study.job.level(g, j) for j in range(4)] == levels


def test_inward_spin_distribution():
    for g in range(4):
        for j in range(4):
            vy, w = study.launch(study.FIRST+9*g+j)
            assert -.106<=vy<=-.036 and -36<=w[0]<=-23
            assert max(abs(w[1:]))<=4


def test_time_is_reported_separately():
    a = dict(approach=-.5, drift_r=1., rise_r=1., interval_ms=192., first_ms=85.)
    links = check.match({55:a, 56:dict(a,first_ms=123.)}, {1:a, 2:None, 3:dict(a, approach=-1.1)})
    assert links['valid']==2 and links['n']==3
    assert links['neighbors']==2 and links['distinct']==1
    assert links['with_delay']==1 and links['timed'][55]==[1]
    assert links['timed'][56]==[]


def test_screen():
    a = dict(neighbors=2)
    b = dict(neighbors=4,links={55:[],56:[3],57:[]})
    assert check.screen(a,b)
    assert not check.screen(dict(neighbors=3),b)
    assert not check.screen(a,dict(b,links={55:[],56:[],57:[]}))
