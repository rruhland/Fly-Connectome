import numpy as np

from scripts.experimental import tt129_failed_context as tt
from scripts.experimental import tt129_commitment as commit
from scripts.experimental import tt129_reopen as early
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


def test_recorded_negative_trials_repeat_without_motor_reward():
    results=tt.stored(tt.REPEAT)
    assert results["complete"]
    failed={6500,7776}
    for r in results["rows"]:
        for m,arms in r["arms"].items():
            assert len(arms)==2 and r["paired"][m]["same_first"]
            assert all(p["first_pay"] == (r["id"] not in failed) for p in arms)
            if r["id"] in failed:
                assert r["paired"][m]["same_commands"] and r["paired"][m]["same_events"]
                assert all(p["memory"]["before"]==p["memory"]["after"] for p in arms)


def test_actual_reopening_changes_action_without_granting_reward_for_twin_votes():
    d=tt._read(early.OUT)
    assert d["complete"] and d["protocol"]==tt._hash(early.PLAN)
    assert [r["stage"] for r in d["rows"]]==["repeat","repeat"]
    for r in d["rows"]:
        assert r["same_first"]
        assert all(x["proposed"]==140 and x["pre_return_change"] and x["issued"] for x in r["measures"].values())
        assert all(x["confirmation"]["robust"]==9 and not x["first_pay"] and x["motor_paid"]==0
                   for x in r["measures"].values())


def test_original_complete_motion_was_issued_through_physical_impact():
    d=tt._read(commit.OUT)
    assert d["complete"] and d["protocol"]==tt._hash(commit.PLAN)
    assert [r["id"] for r in d["rows"]]==[6500,7776]
    for r in d["rows"]:
        assert r["one_actual_launch"] and r["first_encoder_command_difference"]<1e-9
        actual=r["actual"]
        assert r["issued_nominal_controls"]*tt.mpc.DT > r["nominal"]["contact_s"]
        assert actual["controls"][:r["issued_nominal_controls"]]==r["direct_motion"][:r["issued_nominal_controls"]]
        assert actual["matched_near_bounce"] and actual["actual"] is not None
        assert not actual["landed"] and actual["clearance"]["penetration_samples"]==0
