import numpy as np
from scripts.continual import posture_transfer as s


def test_frozen_revisit_and_cold_are_matched():
    with np.load(s.memory.DATA) as p,np.load(s.DATA) as d:
        carry = s.transfer('carry',p,d)
        frozen = s.transfer('frozen',p,d)
        reset = s.transfer('reset',p,d)
        assert frozen['before']==frozen['after']==carry['before']
        assert carry['first']==reset['first']==frozen['first']
        assert reset['second']==s.play(s.memory.Tracker('carry'),d)
        assert frozen['second'][0]==carry['second'][0]


def test_one_outcome_per_choice_and_no_revisit_update():
    with np.load(s.memory.DATA) as p,np.load(s.DATA) as d:
        first,later = dict(p),dict(d)
    choices = s.transfer('carry',first,later)
    for k,data in [('first',first),('second',later)]:
        mask = np.ones(len(data['index']),bool)
        mask[choices[k]] = False
        data['error'][mask] = -1.e9
        data['win'][mask] ^= True
        data['stress'] ^= True
    assert choices==s.transfer('carry',first,later)


def test_unchanged_method_and_transfer_records():
    out = s.report()
    assert out==s.read(s.ROOT/'results.json')
    assert out['original']==[46,35]
    one = s.read(s.memory.ROOT/'results.json')
    for role in ('carry','wins','faults','simple','geometry','latest'):
        assert one['selected'][role]==out['choices'][role]['first']


def test_within_arrival_comparison_counts_ties():
    from scripts.continual import posture_limits as limits
    assert limits.pairs(np.array([.1,.2,.1]),np.array([True,False,False]))==.75
    assert limits.pairs(np.array([.1,.2]),np.ones(2,bool)) is None
    assert limits.report()==s.read(s.ROOT/'limits.json')
