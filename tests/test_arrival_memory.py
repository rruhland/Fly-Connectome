from scripts.continual import arrival_memory as study


def test_first_confirmation_only():
    records = [dict(n=1,cue=dict(time=.25),label=None),
               dict(n=1,cue=dict(time=.26),label=None),
               dict(n=2,cue=None,label=True,request=dict(time=.5))]
    assert not list(study.revisions(records[:-1]))
    assert list(study.revisions(records+records[-1:]))==[(1,7.5)]


def test_held_out_timing():
    d = study.load(study.ROOT/'results.json',set())
    assert study.train(d['data'][study.first.ROOT.name])==d['model']
    assert study.measure(d['data'][study.fresh.ROOT.name],d['model'])==d['panels'][study.fresh.ROOT.name]['all']
    assert not d['advance']
