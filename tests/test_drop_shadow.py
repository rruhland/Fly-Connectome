"""CL1991. Public proposal reproducibility and never confusing a proposal with a receipt."""
from copy import deepcopy
from dataclasses import replace
import gzip
import json

import numpy as np
import pytest

from scripts.continual import drop_shadow_score as sc
from scripts.continual.drop_shadow_trial import field,start,ROOT,ROLES


def scene(i):
    return json.loads(gzip.decompress((ROOT/f"scene-{i}.json.gz").read_bytes()))


def first():
    r=scene(6)["rounds"][0]
    return r["streams"][r["players"]["curve"]["tag"]]


def test_transaction():
    a=start("curve")
    (o,_,r),*_ = sc.packets(first())[0]
    for action in (lambda:a.predict(o),lambda:a.accept(r),a.finish):
        with pytest.raises(RuntimeError):
            action()
    initial=a.save()
    a.begin()
    a.predict(o)
    for action in (a.begin,lambda:a.predict(o),a.finish,a.save,lambda:a.restore(initial)):
        with pytest.raises(RuntimeError):
            action()
    a.accept(r)
    assert a.finish() is None
    assert a.save()==initial


def test_actual_receipt_interrupts_and_commit_is_explicit():
    a=start("curve")
    before=a.save()
    events,v=sc.packets(first())
    a.begin()
    a.session.vision=sc.study.Replay(v)
    for o,_,r in events:
        a.predict(o)
        a.accept(r)
    assert a.finish(commit=False) is not None
    assert a.save()==before
    a.begin()
    a.session.vision=sc.study.Replay(v)
    for i,(o,_,r) in enumerate(events):
        decision=a.predict(o)
        if i>5:
            assert decision.ended and not decision.enabled and not any(decision.change)
        a.accept(replace(r,valid=False) if i==5 else r)
    assert a.finish() is None
    assert a.save()==before


def test_serialization_order_and_incompatibility():
    events,v=sc.packets(first())
    a=start("curve")
    w=a.weights()
    sc.study.replay(a,events,v)
    state=json.loads(json.dumps(a.save()))
    b=start("curve")
    b.restore(state)
    assert a.save()==b.save() and not np.array_equal(w,b.weights())
    np.testing.assert_array_equal(a.weights(),b.weights())
    for mode in ("desk","previous"):
        with pytest.raises(ValueError):
            start(mode).restore(state)


def test_forged_frame_and_receipt():
    stream=deepcopy(first())
    o=next(row[0] for row in stream["events"] if row[0]["frames"])
    o["frames"][0]["processed"]=o["time"]+1.
    with pytest.raises(AssertionError):
        sc.packets(stream)
    broken=scene(6)
    for s in broken["rounds"][0]["streams"].values():
        s["events"][0][-1]["issued"][2]+=.002
    with pytest.raises(AssertionError):
        list(sc.audit(broken))


def test_reissue_two_held_histories_and_earlier_state():
    for i in (0,6):
        d=scene(i)
        events=list(sc.audit(d))
        assert len(events)==3
        report=sc.panel(events)
        assert report["comparison"]["broad"]["same"]>=1
        assert d["rounds"][0]["players"]["curve"]["before"]==start("curve").save()
    assert len(sc.packets(first())[0])==field.STEPS


def test_all_histories_and_displacement():
    s=json.loads(sc.OUT.read_bytes())
    assert not s["advance"]
    all_data=s["data"]["all"]["data"]
    assert all(a["n"]==36 and a["first"]==0 and a["armed"]==32 for a in all_data.values())
    main=s["data"]["later"]
    assert [main["data"][k]["powers"] for k in ROLES]==[22,17,18,17]
    assert main["comparison"]["broad"]["power1"]==dict(total=4,trimmed=2,gained=5,lost=1)
    assert main["comparison"]["broad"]["power2"]["total"]==0
    assert s["data"]["0.55"]["data"]["curve"]["runs"][:2]==[7,0]
    assert not any(r["runs"][1] for r in s["data"]["tilt"]["data"].values())
