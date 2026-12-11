from scripts.experimental import tt615_fresh_transfer as T, tt615_report as R
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_carry_uses_only_the_registered_historical_memory_and_then_continues():
    p = _read(T.PLAN)
    R.check_deck(p)
    assert T.Memory("carry").state()==p["start"]
    assert T.Memory("cold").state()==T.Memory("frozen").state()==T.BASE("carry").state()
    for role in ("cold","carry","frozen"):
        state = T.Memory(role).state()
        for i in range(24):
            z = _read(T.path(role,i))
            assert z["start"]==state and z["complete"] and z["points"][-1]["reason"]=="arm_fault"
            state = T.Memory(role,z["end"]).state()
            assert state==z["end"]
        if role=="frozen":
            assert not state["n"]
        else:
            assert state["n"]-state["wins"]==(48 if role=="carry" else 24)


def test_native_best_warm_reissue_and_paired_gate():
    d = _read(T.ROOT/"summary.json")
    assert d["protocol"]==_hash(T.PLAN)
    assert all(c["matched_first"]==24 for c in d["carry_vs"].values())
    a = d["results"]["carry"]
    i = a["scores"].index(a["best"])
    w = _read(T.ROOT/f"witness-{i:02}.json.gz")
    assert w["source"]==_hash(T.path("carry",i)) and w["returns"]==a["best"]
    assert all(p["clearance"]["clear"] for p in w["points"])
    assert not d["gates"]["panel"] and d["gates"]["accelerated"]
