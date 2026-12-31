import ast
from dataclasses import replace
from pathlib import Path
import json
import gzip

import numpy as np
import pytest

from scripts.continual import field_session as policy, field_session_score as s


@pytest.fixture(scope="module")
def lane():
    p = s.d.draw(np.random.default_rng(195890),8,60,"quick").params[0]
    w = np.load(s.audit.MOTORS["quick"])["weights"]
    return w,s.run(p,policy.Session(w),s.view(1958900,False,"proxy"),details=True)


def test_public_reexecution(lane):
    w,(row,frames,trace) = lane
    assert row["power"]>0 and row["registered"]
    session = policy.Session(w)
    for t,(obs,req,receipt) in enumerate(frames):
        assert session.predict(obs)==req
        session.accept(receipt)
        assert np.max(np.abs(np.array(req.change)))<=8*policy.TICK
        if not req.enabled:
            assert not any(req.change)
    assert trace.shape==(1,60,22,26)


def test_acknowledgment_precedes_next_proposal(lane):
    w,(_,frames,_) = lane
    sess = policy.Session(w)
    with pytest.raises(RuntimeError):
        sess.accept(frames[0][-1])
    sess.predict(frames[0][0])
    with pytest.raises(RuntimeError):
        sess.predict(frames[1][0])
    sess.accept(replace(frames[0][-1],ack=None))
    assert sess.predict(frames[1][0]).ended


@pytest.mark.parametrize("reason",["different","timing","hold","invalid"])
def test_interrupt(lane,reason):
    w,(row,frames,_) = lane
    sess = policy.Session(w)
    n = row["start"]+2
    for obs,expected,reply in frames[:n]:
        assert sess.predict(obs)==expected
        sess.accept(reply)
    o = frames[n][0]
    o = {"hold":replace(o,hold=True),"invalid":replace(o,valid=False),
         "timing":replace(o,time=o.time+.08),
         "different":replace(o,ref=tuple(np.array(o.ref)+.005))}[reason]
    result = sess.predict(o)
    assert result.ended and not result.enabled and not any(result.change)


def test_stale_and_no_rearm(lane):
    w,(row,frames,_) = lane
    sess = policy.Session(w)
    first = row["start"]+1
    for i,(o,_,_) in enumerate(frames):
        if first<=i<first+10:
            o = replace(o,frames=())
        if i:
            o = replace(o,ref=reply.issued)
        proposal,reply = s.issue(sess,o)
        if i>first+6:
            assert proposal.ended and not any(proposal.change)


def test_records():
    for mode,expected in (("proxy",576),("mjpg",72)):
        data = json.loads(gzip.decompress((s.ROOT/f"{mode}.json.gz").read_bytes()))
        assert sum(map(len,data["rows"].values()))==expected
        for key,rows in data["rows"].items():
            assert s.score(rows)==data["summary"][key]
            for row in rows:
                u = np.array(row["command"])
                assert np.max(abs(u))<=34
                assert np.max(abs(np.diff(u,axis=0)))<=8
                assert not np.any(u[:row["start"]])
                assert not np.any(np.diff(u[max(0,row["end"]-1):],axis=0))
                assert row["power"]<=row["all_power"]
                if key.endswith("_strict"):
                    assert row["active"]==bool(row["confirm"])


def test_imports():
    tree = ast.parse(Path(policy.__file__).read_text())
    public = {"field_rates","field_vision","dataclasses","math","numpy"}
    for n in ast.walk(tree):
        if not isinstance(n,(ast.ImportFrom,ast.Import)):
            continue
        if isinstance(n,ast.ImportFrom) and n.module:
            assert n.module in public
        else:
            assert {a.name for a in n.names}<=public
