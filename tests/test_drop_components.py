from scripts.continual import drop_components_score as score


def example():
    y = dict(half=10,static=9,empty=8,shuffle=7,both=5,assisted=11,aligned=2)
    return [{k:dict(flights=n) for k,n in y.items()} for _ in range(4)]


def test_independent_effects_require_both_strata():
    rows = example()
    d = score.summarize(rows)
    assert d['vertical'] and d['joint'] and d['advance']
    assert d['interaction']==[0]*4
    for r in rows:
        r['both']['flights'] = 7
    d = score.summarize(rows)
    assert d['vertical'] and not d['joint'] and d['interaction']==[2]*4
    for r in rows:
        r['both']['flights'] = 8
    assert not score.summarize(rows)['vertical']


def test_joint_memory_is_separate_from_updates_and_assistance():
    rows = example()
    for r in rows:
        r['static']['flights'] = 10
    d = score.summarize(rows)
    assert d['joint'] and d['motor'] and not d['updates'] and not d['advance']
    for r in rows:
        r['assisted']['flights'] = 13
    assert not score.summarize(rows)['motor']


def test_stereo_check_ignores_future_views_and_derivative_seed():
    from scripts.continual.drop_components_timing import early
    r = dict(history=[[0 if i in (6,8,10,12) else None] for i in range(13)],
             views=['pending','outside','outside','both','both','both'])
    assert not early(r,10)['early_stereo']
    assert early(r,12)['early_stereo']
