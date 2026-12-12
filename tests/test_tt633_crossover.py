import numpy as np

from scripts.experimental import tt633_crossover as T, tt634_preparation as learn, tt634_report as audit
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_commands_swap_without_replacing_feedback():
    whole = list(range(20))
    late = list(range(30,50))
    assert T.blocks("prep",whole,late)==whole[:10]+[None]*10
    assert T.blocks("finish",whole,late)==[None]*10+whole[10:]
    assert T.blocks("splice",whole,late)==whole[:10]+late[10:]


def test_crossover_reissues_all_rescues():
    summary = _read(T.ROOT/"summary.json")
    proof = _read(T.ROOT/"signed.json")
    assert proof["summary"]==_hash(T.ROOT/"summary.json")
    assert {(r["id"],r["role"]) for r in proof["proofs"]}=={
        (i,k) for k in T.ROLES for i in summary["stats"][k]["saved"]}
    assert all(r["clearance"]["penetration_samples"]==0 for r in proof["proofs"])


def test_aggregate_preparation_reward_accounts_for_wins_and_losses():
    assert audit.advantage([1,0,0],[0,1,1])==1
    assert audit.advantage([0,1,0],[0,0,1])==0
    assert audit.advantage([1,1,1],[1,0,1])==-1


def test_prep_hands_back_to_the_live_student():
    u = np.zeros(6)
    act = learn.Intervention(np.full((10,6),.3),"base",None,None)
    for j in range(21):
        issued = act(None,None,None,None,None,None,None,u,None)
        np.testing.assert_array_equal(issued,.3 if j<10 else 0.)


def test_every_training_arrival_has_both_prefixes_and_all_three_finishes():
    result = _read(learn.ROOT/"summary.json")
    assert len(result["rows"])==59
    for row in result["rows"]:
        assert row["stock"][0]==row["paid"]
        assert audit.advantage(row["stock"],row["guide"])==row["advantage"]
