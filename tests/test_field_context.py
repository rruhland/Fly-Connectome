import ast
import gzip
from pathlib import Path
import json
import numpy as np
import pytest

from scripts.continual import field_context as context, field_context_score as scorer


@pytest.fixture(scope="module")
def data():
    return json.loads(gzip.decompress((scorer.ROOT/"results.json.gz").read_bytes()))


@pytest.fixture(scope="module")
def bank():
    return dict(np.load(scorer.BANK))


def test_public_boundary():
    tree = ast.parse(Path(context.__file__).read_text())
    names = [k.name for n in ast.walk(tree) if isinstance(n,ast.Import) for k in n.names]
    names += [n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert set(names)=={"numpy","dataclasses"}


def test_closed_loop_and_saved_control(data,bank):
    assert len(data["games"])==24
    for g in data["games"]:
        assert scorer.sequence(g,bank,"carry")==data["history"]["carry"][g["i"]]
    assert data["history"]["broad"]==data["history"]["frozen"]
    assert sum(row["power"] for game in data["history"]["carry"] for row in game)==323


def test_random_ordered_history(data,bank):
    from copy import deepcopy
    game = data["games"][0]
    changed = deepcopy(game)
    for trial in changed["episodes"]:
        for arm in trial:
            arm["row"]["power"] = 123456
            arm["row"]["hits"] = []
            arm["row"]["active"] = False
            arm["row"]["command"] = []
    changed["meta"] = None
    before = scorer.sequence(game,bank,"carry")
    after = scorer.sequence(changed,bank,"carry")
    assert all(a["state"]==b["state"] for a,b in zip(before,after))
    changed["episodes"] = changed["episodes"][:4]
    assert scorer.sequence(changed,bank,"carry")==after[:4]


def test_single_mode_updates(data,bank):
    item = next(e["evidence"] for g in data["games"] for p in g["episodes"] for e in p
                if e["evidence"] is not None)
    e = context.Evidence(**item)
    a = context.Memory(bank,"first")
    assert a.choose()==2
    a.learn(2,None)
    assert a.count==0
    a.learn(2,e)
    raw = a.checkpoint()
    a.learn(1,e)
    assert a.count==1 and a.checkpoint()==raw
    b = context.Memory(bank,"first")
    b.restore(json.loads(json.dumps(raw)))
    assert b.checkpoint()==raw
    for key,value in (("mode","wrong"),("belief",[0.,float("nan"),0.]),("count",-1),("schema",2)):
        with pytest.raises(ValueError):
            b.restore(dict(raw,**{key:value}))
        assert b.checkpoint()==raw


def test_trace_faults():
    assert context.encode([],[],[],[]) is None
    n = 20
    q = np.zeros((n,3))
    e = context.encode(q,q,np.ones(n),np.ones(n))
    assert np.isfinite(e.values()).all()
    measurement = [0.]*n
    measurement[5] = float("nan")
    assert context.encode(q,q,np.ones(n),measurement) is None
    q[-2:] = 200
    assert e==context.encode(q,q,np.ones(n),np.ones(n))


def test_only_intended_setup_changes():
    for i in range(24):
        p,_ = scorer.world(i)
        for block in (slice(0,4),slice(4,8),slice(8,12)):
            assert np.max(np.ptp(p[block,31:115],axis=0))==0.
        assert (p[0,:115]==p[-1,:115]).all()
        assert (p[0,141:]==p[-1,141:]).all()
        assert (p[0,109]==p[4,109])==(i<8)
        assert ((p[0,31:58]==p[4,31:58]).all())==(8<=i<16)
