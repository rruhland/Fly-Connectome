from scripts.experimental import tt618_teaching_window as T
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_complete_failed_set_same_exposure_controls_and_teacher_windows():
    p = _read(T.PLAN)
    f = _read(T.fresh.ROOT/"summary.json")
    failures = [i for i,n in enumerate(f["results"]["carry"]["scores"]) if n==0]
    assert [c["index"] for c in p["cases"] if not c["paid"]]==failures
    assert len({c["id"] for c in p["cases"]})==12
    assert [c["width"] for c in p["cases"][:6]]==[c["width"] for c in p["cases"][6:]]
    for role,(lo,hi) in T.ROLES.items():
        for i,c in enumerate(p["cases"]):
            z = _read(T.ROOT/f"{i:02}-{role}.json.gz")
            assert z["protocol"]==_hash(T.PLAN) and z["calls"]==list(range(lo,hi,5))
            assert [v["j"] for v in z["examples"]]==list(range(lo,hi))
            assert [v["issued"] for v in z["examples"]]==z["actions"][z["onset"]+lo:z["onset"]+hi]
