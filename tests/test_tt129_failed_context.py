import numpy as np

from scripts.experimental import tt129_failed_context as tt
from scripts.experimental.tt129_reopen import Trigger


def receipt(key,ordinal,success,issued):
    return dict(key=key.tolist(),ordinal=ordinal,success=success,issued=issued)


def test_local_failure_advances_only_a_nearby_public_context():
    first=np.zeros(17)
    distant=np.ones(17)
    book=tt.Book([receipt(first,0,False,False)])
    assert book.choose(first,"memory",80)==1
    assert book.choose(first+.02,"memory",80)==1
    assert book.choose(distant,"memory",80)==0
    assert book.choose(first,"blind",80)==book.choose(distant,"blind",80)==80
    assert book.choose(first,"fixed",80)==0


def test_only_physical_reward_from_issued_probe_is_retained():
    key=np.zeros(17)
    book=tt.Book([receipt(key,0,False,False),receipt(key,1,True,False)])
    assert book.choose(key,"frozen",80)==0
    book.rows.append(receipt(key,3,True,True))
    assert book.choose(key,"memory",80)==book.choose(key,"frozen",80)==3
    book.rows.append(receipt(key,3,False,True))
    assert book.choose(key,"memory",80)==1


def test_common_baseline_keeps_exact_regulation_direction_cloud():
    count=(28,tt.opt.RANK)
    base=tt.Orbit(63,0).normal(size=count)
    stock=np.random.default_rng([tt.tt.SALT,1063]).normal(size=count)
    assert np.array_equal(base,stock)
    edited=tt.Orbit(63,1).normal(size=count)
    assert np.array_equal(edited,tt.Orbit(63,1).normal(size=count))
    assert edited.shape==base.shape and not np.array_equal(edited,base)
    assert not np.array_equal(edited,tt.Orbit(63,2).normal(size=count))


def test_first_aim_is_fixed_for_practice_and_independent_for_transfer():
    p=tt.preflight()
    for item in p["roster"]:
        c=item["card"]
        draw=lambda ca,j:tt.tt.draw(ca,j,"random",None)[0]
        assert len(set(item["future_seeds"]))==len(item["future_seeds"])
        assert draw(c,0)==draw(dict(c,reply_seed=item["future_seeds"][0]),0)
        assert draw(dict(c,reply_seed=item["future_seeds"][0]),1)!=draw(dict(c,reply_seed=item["future_seeds"][1]),1)
        assert draw(c,0)!=draw(item["nearby"],0)


def test_confident_regulation_reopening_needs_a_previous_matching_error():
    trigger=Trigger([np.zeros(17)],ordinal=0,arbitrary=2)
    assert trigger.had_prediction_error(np.ones(17)*.12)
    assert not trigger.had_prediction_error(np.ones(17)*.35)
    assert Trigger([],arbitrary=2).arbitrary==2
    assert not Trigger([]).had_prediction_error(np.zeros(17))
