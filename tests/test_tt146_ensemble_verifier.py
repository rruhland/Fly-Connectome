import numpy as np

from scripts.experimental import tt146_ensemble_verifier as study


def row(legal, votes, score):
    return dict(legal=legal,votes=votes,score=score)


def test_same_finalists_reorder_only_with_dual_support_and_a_clear_rejection():
    nominal=[row(True,2,-1),row(True,2,0),row(False,2,-2)]
    alternate=[row(False,0,2),row(True,1,0),row(True,2,-3)]
    assert study.pick(nominal,alternate)[:2] == (0,1)
    assert study.pick(nominal[:1],alternate[:1])[:2] == (0,0)
    assert study.pick(nominal,None)[:2] == (0,0)
    nominal[1]['votes']=1
    assert study.pick(nominal,alternate)[:2] == (0,0)
    alternate[0]['votes']=1
    nominal[1]['votes']=2
    assert study.pick(nominal,alternate)[:2] == (0,0)


def test_same_clock_mode_axes_and_unknown_phase():
    old = np.array([.04,-.9,.95,.12,-2.5,.41]); dense=old+np.array([.01,.02,.001,.005,.05,.31])
    views, why=study.condition(old,dense,True,True)
    assert why=='eligible' and set(views)==set(study.MODELS)-{'nominal'}
    np.testing.assert_array_equal(views[study.PRIMARY][[0,1,3,4]],old[[0,1,3,4]])
    np.testing.assert_array_equal(views[study.PRIMARY][[2,5]],dense[[2,5]])
    np.testing.assert_array_equal(views['horizontal-only'][[2,5]],old[[2,5]])
    assert not study.condition(old,dense,False,True)[0]
    assert not study.condition(old,None,True,None)[0]


def test_receipts_match_every_frozen_tape_and_only_current_nominal_choices():
    plan,data=study.checked(),study._read(study.OUT)
    assert data['complete'] and data['protocol']==study._hash(study.PLAN)
    assert [case['case'] for case in data['rows']]==plan['cases']
    assert sum(len(r['labels']) for r in data['rows'])==8
    for row0 in data['rows']:
        base=row0['checks']['nominal']
        i,j,_=study.pick(base,row0['checks'].get(study.PRIMARY))
        assert (i,j)==(row0['nominal_pick'],row0['verifier_pick'])
        if j is not None:
            assert base[j]['legal']
        if len(base)==1:
            assert i==j
    assert study.summarize(data['rows'])==data['summary']
