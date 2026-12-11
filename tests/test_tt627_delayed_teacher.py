from scripts.experimental import tt627_delayed_teacher as T
from scripts.experimental.tt4_transfer_trial import _read


def test_all_unresolved_and_no_replacement():
    p = _read(T.PLAN)
    q = _read(T.D.PLAN)
    ids = [r["case"]["arrival"] for _,z in T.training.records(q) for r in z["rows"]
           if not r["case"]["paid"] and not r["robust"]]
    assert ids==[c["arrival"] for c in p["cases"]]
    for c in p["cases"]:
        for role,begin in T.ROLES.items():
            r = _read(T.ROOT/f'{c["id"]}-{role}.json.gz')
            assert r["calls"]==list(range(begin,20,5))
            assert r["target"]["incoming"]==c["arrival"]
