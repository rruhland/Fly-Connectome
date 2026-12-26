from copy import deepcopy

import numpy as np

from scripts.continual import reply_judge as study


def clean(records):
    return [{k:v for k,v in r.items() if k!='ms'} for r in records]


def test_unplayed_feedback_is_invisible():
    source = study.archive.read(study.SOURCE)['rows']
    first,second = source[:12],source[12:]
    original = study.replay(first,second,'online')
    altered = deepcopy(second)
    for r,o in zip(altered,original,strict=True):
        if o['action'] is not None:
            b = 1-o['action']
            r['paid'][b] = not r['paid'][b]
            r['next'][b] = r['paid'][b]
            r['scores'][b] += 99
    assert clean(original)==clean(study.replay(first,altered,'online'))


def test_kernel_and_immediate_credit():
    a = study.Judge('online')
    b = study.Judge('immediate')
    x = np.zeros(6)
    for judge in (a,b):
        judge.observe(x,0,True,False)
        judge.observe(x,1,True,True)
    assert a.choose(x)==(1,[.5,.75])
    assert b.choose(x)==(0,[.75,.75])


def test_preregistered_contrasts():
    source = study.archive.read(study.SOURCE)['rows']
    result = study.archive.read(study.ROOT/'results.json')
    assert all(study.archive.digest(k)==v for k,v in result['pins'].items())
    for role,stored in result['records'].items():
        assert clean(study.replay(source[:12],source[12:],role))==clean(stored)
        assert study.summarize(stored)==result['stats'][role]
        if role!='online':
            assert study.compare(result['records']['online'],stored)==result['online_vs'][role]


def test_static_comparison_and_single_prior_deletions():
    from math import comb
    from scripts.continual import reply_judge_checks as check
    records = study.archive.read(study.ROOT/'results.json')['records']
    d = study.archive.read(study.ROOT/'checks.json')
    assert all(study.archive.digest(k)==v for k,v in d['pins'].items())
    rows = study.archive.read(study.SOURCE)['rows']
    for role,x in d['static'].items():
        assert check.exchanges(rows[12:],records[role])==x
        assert x['assignments']==comb(x['eligible'],x['selected'])
        assert x['low']<=x['observed']<=x['high']
        assert d['omit'][role]==check.omit_one(rows[:12],rows[12:],records[role],role)
    assert d['writes']==check.incremental(rows[:12],rows[12:],records['online'])


def test_single_update_and_replayed_actions():
    from scripts.continual import reply_write
    data = study.archive.read(study.ROOT/'write.json')
    assert all(study.archive.digest(k)==v for k,v in data['pins'].items())
    rows = study.archive.read(study.SOURCE)['rows']
    original = study.archive.read(study.ROOT/'results.json')['records']['online']
    assert data['origin']==12062 and data['target']==11577
    for name,result in data['modes'].items():
        args = (rows,original,data['origin'],data['target'],name)
        assert result['prefix']==reply_write.intervention(*args,True)
        assert result['sequence']==reply_write.intervention(*args,False)
        assert result['prefix']['action']==int(name!='observed')
