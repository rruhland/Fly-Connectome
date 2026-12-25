from scripts.continual import ready_view as study


def test_only_reference_quality():
    from types import SimpleNamespace as State
    a = State(lock=None,tips=())
    assert study.inspect(a)==dict(lock=False,valid=[])
    b = State(lock=(1,2,3,4),tips=(State(valid=True),State(valid=False)))
    assert study.inspect(b)==dict(lock=True,valid=[True,False])


def test_visibility_regrade():
    d = study.load(study.ROOT/'results.json',set())
    rows = d['data']
    assert len(rows)==len({r['seed'] for r in rows})==140
    assert sum(r['held'] for r in rows)==12
    assert all(r['read']<0 and r['matched']>=10 for r in rows)
    assert study.grade(rows)==d['panels']
