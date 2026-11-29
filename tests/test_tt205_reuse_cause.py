import numpy as np

from scripts.experimental import tt205_reuse_cause as trial
from scripts.experimental import tt205_reuse_report as review


def test_readout_masks_or_negates_one_label_without_changing_record_history():
    options=[(np.full((21,6),i,dtype=float),True) for i in range(8)]
    x=np.zeros(16)
    past=[dict(record=45,motion=trial.source.signature(options[5][0]),query=x.tolist(),paid=False)]
    view=trial.LabelView(past)
    masks=[([45],(),[0,1,2,3,4,6,7]), ([],(),list(range(7))), ([45],(45,),[0,1,2,5,3,4,6])]
    for mask,invert,want in masks:
        view.restrict(mask,past,invert)
        got,_=view.select(options,x,7)
        assert got==want
        assert len(view.history)==1 and not view.history[0][2]


def test_true_paid_new_record_is_not_masked_by_old_record_control():
    context=[0.]*16
    old=dict(record=45,motion='old',query=context,paid=False)
    new=dict(motion='new',query=context,paid=True)
    bank=trial.LabelView([old])
    bank.restrict([], [old])
    bank.add(new)
    assert [(s,v) for s,x,v in bank.labeled_history()]==[('new',True)]


def test_actual_ancestry_traces_refinement_back_to_retrieved_root():
    note=dict(tick=5,selected=2,prepared_index=None,candidates=[
        dict(kind='retrieval',sha256='parent',prior=dict(sha256='old')),
        dict(kind='transport',sha256='middle',parent=0),
        dict(kind='refinement',sha256='applied',parent=1)])
    v=review.root_at([note],5)
    assert [r['hash'] for r in v['route']]==['applied','middle','parent']
    assert v['root']==dict(sha256='old')
