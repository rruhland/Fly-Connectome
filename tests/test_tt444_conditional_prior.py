import numpy as np

from scripts.experimental import tt444_conditional_prior as t


def row(k,release,paid=True,j=0,unselected=True):
    return dict(key=k.tolist(),release=release,option=j,legal=paid,powered=paid,
                flight=.7 if paid else None,actual_changed=j>0,neutral_training=unselected,observed_neutral_at_choice=.50)


def test_terminal_prior_can_rank_exploration_but_cannot_grant_held_authority():
    k=np.zeros(12); old=[row(k,i,i%3!=0) for i in range(20)]
    past=[row(k,100+i,j==2,j) for i in range(3) for j in range(1,7)]
    a=t.Book(old,past); b=t.Book(old)
    rng=np.random.default_rng(30); ok=np.ones(7,bool)
    cold=b.choose(k,ok,rng,True)[1]
    warm=a.choose(k,ok,rng,True)[1]
    assert cold['neutral_at_choice']==warm['neutral_at_choice']
    assert warm['all_probe_probabilities'][2]>cold['all_probe_probabilities'][2]
    assert all(v>0 for v in warm['all_probe_probabilities'][1:])
    assert a.choose(k,ok,rng,False)[0]==0


def test_deployment_requires_distinct_earned_power_in_compatible_real_body_states():
    k=np.zeros(12);ok=np.ones(7,bool);old=[row(k,i,i%2==0) for i in range(30)]
    g=t.Book(old,());rng=np.random.default_rng(40)
    for _ in range(3):g.add(row(k,1000,True,2))
    assert g.choose(k,ok,rng,False)[0]==0
    g.add(row(k,1001,True,2));g.add(row(k,1002,True,2))
    assert g.choose(k,ok,rng,False)[0]==2
    assert g.choose(k+10,ok,rng,False)[0]==0


def test_post_probe_neutral_is_not_an_unselected_baseline():
    k=np.zeros(12);book=t.Book([row(k,0)])
    book.add(row(k,2,False,0,False))
    assert not book.live and not book.probes
    book.add(row(k,3,True,0,True))
    assert len(book.live)==1
