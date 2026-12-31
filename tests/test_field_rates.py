import ast
from pathlib import Path
import json
import gzip

import numpy as np
import pytest

from scripts.continual import field_drops as d, field_rates as rates, field_rates_train as train
from scripts.continual import field_rates_score as audit


def test_model_separation():
    tree = ast.parse(Path(rates.__file__).read_text())
    assert [(n.names[0].name) for n in ast.walk(tree) if isinstance(n,ast.Import)]==["numpy"]
    assert not any(isinstance(n,ast.ImportFrom) for n in ast.walk(tree))


def test_stops():
    r = np.arange(-34.,35.)[:,None]
    for v in range(-8,9):
        reachable = (r+np.sign(v)*max(0,abs(v)-4)>=-34)&(r+np.sign(v)*max(0,abs(v)-4)<=34)
        for desire in (-1000.,2.,1000.):
            w = rates.bound(desire,r,float(v))
            assert (((abs(w)<=8)&(abs(w-v)<=4)&(abs(r+w)<=34))|~reachable).all()
            assert ((abs(r+w+np.sign(w)*np.maximum(0,abs(w)-4))<=34)|~reachable).all()


@pytest.mark.parametrize("group",audit.TYPES)
def test_public_actions(group):
    config = d.draw(np.random.default_rng(123),12,34,group)
    w = np.load(audit.MOTORS[audit.MATCH[group]])["weights"]
    score,(dense,u,active,gap,speed) = train.play(config,w,trace=True)
    assert active.any()
    assert np.isfinite(score).all()
    assert (np.max(np.abs(u),axis=(0,1))<=[0,34,34,34,0]).all()
    q = np.rint(dense[:,:,-1,d.c.Q])[:,:,1:4]
    zero = np.zeros((len(config.params),1,3))
    current = np.concatenate((zero,u[:,:-1,1:4]),axis=1)
    v = np.diff(current,axis=1,prepend=zero)
    body = np.concatenate((zero,q[:,:-1]),axis=1)
    change = np.diff(body,axis=1,prepend=zero)
    for k in range(u.shape[1]):
        act = rates.rates(w,current[:,k],v[:,k],body[:,k],change[:,k],gap[:,k],speed[:,k])
        act[~active[:,k]] = 0.
        np.testing.assert_array_equal(u[:,k,1:4],current[:,k]+act)


def test_prefix_independence():
    conf = d.draw(np.random.default_rng(44),4,30)
    w = np.load(audit.MOTORS["broad"])["weights"]
    _,x = train.play(conf,w,trace=True)
    conf.errors[:,14:] = 120.
    _,y = train.play(conf,w,trace=True)
    for a,b in zip(x,y):
        np.testing.assert_array_equal(a[:,:14],b[:,:14])
    assert np.max(abs(x[1][:,15:]-y[1][:,15:]))>0


def test_score_ignores_first_and_stops_at_unqualified_return():
    hits = np.array([[0.,.22],[.13,.045],[.05,.06],[.13,.052]])
    assert audit.sequence(hits)==1 and audit.sequence(hits,.050)==0
    assert audit.sequence(np.empty((0,7)))==0


def test_deterministic_search():
    ab = [train.train(237,"desk",2,count=4,steps=16,size=6) for _ in range(2)]
    for key in ("weights","history","waves"):
        np.testing.assert_array_equal(ab[0][key],ab[1][key])


def test_preserved_panel():
    report = json.loads(gzip.decompress((train.ROOT/"results.json.gz").read_bytes()))
    for group in audit.TYPES:
        for name,rows in report["rows"][group].items():
            assert len(rows)==192
            assert audit.summary(rows)==report["summary"][group][name]
            if name=="stationary":
                assert all(not r["power"] for r in rows)
