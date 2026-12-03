import numpy as np

from scripts.experimental import tt448_checkpoint_continuation as t


def archived(k,rel,a,paid=True):
    return dict(release=rel,key=k.tolist(),option=a,legal=paid,powered=paid,
                observed_neutral_at_choice=.5)


def witness(k,rel,ref,new,paid=True):
    return dict(release=rel,key=k.tolist(),default=ref,chosen=new,legal=paid,powered=paid,
                unmodified_before_probe=False,actual_modified=True,
                baseline_at_choice=.45,flight=.55)


def test_default_is_preserved_when_prior_unproven_and_can_be_replaced_neutrally():
    k=np.zeros(12);ok=np.ones(7,bool);rng=np.random.default_rng(30)
    ordinary=[archived(k,i,6,i%2==0) for i in range(8)]
    prior=[archived(k,200+i,1,True) for i in range(3)]
    r=t.Revision(ordinary,prior)
    assert r.choose(k,6,ok,rng,False)[0]==6
    alternative,log=r.choose(k,6,ok,rng,True)
    assert alternative!=6 and log['probability'][6]==0.
    assert all(log['probability'][j]>0 for j in range(6))
    r.add(witness(k,100,6,0));r.add(witness(k,101,6,0))
    assert r.choose(k,6,ok,rng,False)[0]==0
    assert r.choose(k,5,ok,rng,False)[0]==5


def test_incumbent_value_is_conditioned_on_the_actually_chosen_prior_action():
    k=np.zeros(12);earlier=[archived(k,j,0,False) for j in range(10)]
    base=earlier+[archived(k,100+j,6,True) for j in range(10)]
    assert t.same_expected(k,base,0)[0]<.20
    assert t.same_expected(k,base,6)[0]>.90
