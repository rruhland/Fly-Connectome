import ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.continual import soft_contact as m
from scripts.continual import field_rates as rates, field_rates_train as parent, field_drops as d
from scripts.continual import soft_contact_train as t, soft_contact_capacity as capacity


def test_import_boundary():
    root = ast.parse(Path(m.__file__).read_text())
    for node in ast.walk(root):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert getattr(node, "module", None) is None
            assert {n.name for n in node.names} <= {"numpy", "field_rates"}


def test_bad_shape_and_finite():
    with pytest.raises(ValueError):
        m.Motor(np.zeros(m.DIM+1))
    with pytest.raises(ValueError):
        m.Motor(np.full(m.DIM, np.nan))


@pytest.mark.parametrize("kind", ["inherit", "empty"])
def test_parent_exact(kind):
    drops = d.draw(np.random.default_rng(195931), 12, 40, "desk")
    w = np.load(t.PARENT)["weights"]
    _, (dense, u, active, *_) = parent.play(drops, w, trace=True)
    if kind == "inherit":
        _, got = t.play(drops, m.inherit(w), trace=True)
    else:
        _, got = t.play(drops, np.zeros(m.DIM), parent=w, reserve=True, trace=True)
    for expected, observed in zip((dense, u, active), got):
        np.testing.assert_array_equal(expected, observed)


@pytest.mark.parametrize("kind", [m.Motor, m.Residual, m.Reserve, m.Deferred])
def test_single_callback_and_independence(kind):
    rng = np.random.default_rng(195932)
    w = rng.normal(0., 4., (4,m.DIM))
    options = dict(parent=np.load(t.PARENT)["weights"]) if kind != m.Motor else {}
    group = kind(w, 4, history=True, **options)
    singles = [kind(x, 1, history=True, **options) for x in w]
    ref = np.zeros((4,3))
    rate = ref.copy()
    prev = ref.copy()
    for t0 in range(70):
        q = np.rint(ref + rng.normal(0., 3., ref.shape))
        gap = rng.uniform(.03,.18,4)
        speed = rng.uniform(-1.,1.,4)
        active = t0 >= np.arange(4)
        output = group.step(ref, rate, q, q-prev, gap, speed, active)
        for i in range(4):
            if active[i]:
                cue = SimpleNamespace(height=gap[i], speed=speed[i])
                u = singles[i].infer(ref[i], rate[i], q[i], q[i]-prev[i], cue)
                np.testing.assert_array_equal(output[i], u)
            else:
                assert not output[i].any()
        prev = q
        # A deliberately different receipt is handed back as the next rate.
        issued = rates.bound(rng.normal(0., 7., output.shape), ref, rate) if t0%7==0 else output
        issued[~active] = 0.
        assert np.max(abs(output)) <= 8
        assert np.max(abs(output-rate)) <= 4
        assert np.max(abs(ref+output)) <= 34
        rate = issued
        ref = ref + rate


def test_hindsight_bounds_and_no_early_proposal():
    rng = np.random.default_rng(195933)
    u = capacity.bounded(rng.normal(0., 14., (7, 80, 3)), np.arange(7))
    assert not u[:,:,[0,4]].any()
    for i, row in enumerate(u):
        assert not row[:i].any()
    rates0 = np.diff(u, axis=1, prepend=0.)
    assert np.max(abs(rates0)) <= 8
    assert np.max(abs(u)) <= 34
    assert np.max(abs(np.diff(rates0, axis=1, prepend=0.))) <= 4


def test_extra_trees_transcription():
    from scripts.continual import soft_contact_choice_fit as fit, soft_contact_choice as choice
    rng = np.random.default_rng(195934)
    x = rng.normal(size=(300,18))
    y = np.zeros((300,4))
    y[:,1] = np.sign(x[:,0])
    trees = choice.Trees(**fit.train(x,y,5))
    assert np.mean((trees.score(x)[:,1]>0)==(y[:,1]>0))>.85


def test_common_prefix_from_earliest_command_difference():
    from scripts.continual import soft_contact_score as score, soft_contact_choice as choice
    from scripts.continual import field_court as c
    weights = np.load(t.PARENT)["weights"]
    corrections = [np.load(t.ROOT/f"motor-{k}.npz")["weights"] for k in (195906,195908,195909)]
    drops = d.draw(np.random.default_rng(195935),8,40,"desk")
    for chosen,name in enumerate(("desk","rise","reserve","deferred")):
        class Always:
            @staticmethod
            def score(x):
                return np.eye(4)[np.full(len(x),chosen)]
        fixed = score.player(name,8)
        switched = choice.Choice(weights,corrections,Always(),8)
        world = c.Court(drops.params)
        camera = d.Side(drops,world.start)
        q = np.zeros((8,3))
        rate,old,ref = q.copy(),q.copy(),q.copy()
        for j in range(40):
            gap,speed,active = camera.read(j)
            args = ref,rate,q,q-old,gap,speed,active
            proposal = switched.step(*args)
            expected = fixed.step(*args)
            np.testing.assert_array_equal(proposal,expected)
            ref,rate = ref+proposal,proposal
            dense = world.step(np.pad(ref,((0,0),(1,1))),dense=True)
            camera.record(dense)
            old,q = q,np.rint(dense[:,-1,2:5])
        assert (switched.choice==chosen).any()


def test_selector_public_boundary():
    from scripts.continual import soft_contact_choice as choice
    tree = ast.parse(Path(choice.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            assert getattr(node, "module",None) is None
            assert {n.name for n in node.names}<= {"numpy","soft_contact","field_rates"}


def test_archives_and_feedback_boundary():
    import gzip
    import json
    from hashlib import sha256
    from scripts.continual import soft_contact_score as score
    for archive in ("camera","results","stability"):
        f = t.ROOT/f"{archive}.json.gz"
        result = json.loads(gzip.decompress(f.read_bytes()))
        for path,want in result["pins"].items():
            assert sha256(Path(path).read_bytes()).hexdigest()==want
        for key,players in result["rows"].items():
            for role,rows in players.items():
                summary = score.summary(rows)
                summary["vs_desk"] = score.matched(players["desk"],rows)
                assert result["summary"][key][role]==summary
                cmd = np.array([r["command"] for r in rows])
                a = np.arange(cmd.shape[1])[None]
                begin = np.array([r["start"] for r in rows])[:,None]
                end = np.array([r["end"] for r in rows])[:,None]
                score.check(cmd, (a>=begin)&(a<end))
                assert all(r["strict"]<=r["power"]<=r["all_power"] for r in rows)
                if archive=="camera":
                    assert all(r["active"]==bool(r["confirm"]) for r in rows)
                if archive=="results" and role in ("full","instant","wrong"):
                    for i,r in enumerate(rows):
                        selected = ("desk","rise","reserve","deferred")[max(0,r["chosen"])]
                        q = players[selected][i]
                        assert r["command"]==q["command"]
                        assert r["hits"]==q["hits"]
        del result


def test_ready_receipt_reexecution():
    from dataclasses import replace
    from scripts.continual import field_session as session, field_session_score as s
    from scripts.continual import soft_contact_score as score
    x = d.draw(np.random.default_rng(195936),4,45,"desk")
    w = np.load(t.PARENT)["weights"]
    for i,p in enumerate(x.params):
        teacher = session.Session(w)
        teacher.infer = score.player("full").infer
        row,log,_ = s.run(p,teacher,s.view(1959360+i,False,"proxy"),steps=45,details=True)
        if row["active"]:
            break
        assert not any(req.enabled for _,req,_ in log)
    replay = session.Session(w)
    replay.infer = score.player("full").infer
    for j,(obs,req,receipt) in enumerate(log):
        assert replay.predict(obs)==req
        replay.accept(receipt)
    # A receipt differing from a proposal affects the next calculation.
    replay = session.Session(w)
    replay.infer = score.player("full").infer
    for j,(obs,req,receipt) in enumerate(log):
        assert replay.predict(obs)==req
        if req.enabled and any(req.change) and j+1<len(log):
            replay.accept(replace(receipt,issued=obs.ref))
            assert not replay.rate.any()
            assert replay.predict(log[j+1][0]).ended
            break
        replay.accept(receipt)
    else:
        pytest.fail("expected an activated test sample")


def test_gain_height_and_clearance():
    import json
    entries = json.loads((t.ROOT/"heights.json").read_text())["gains"]
    camera, = [r for r in entries if r["group"]=="mjpg_desk_195811_base"]
    assert camera["number"]==2 and 45<=camera["full"]["rise"]<50
    assert camera["full"]["clear"]<camera["full"]["rise"]
    pairs = [r for r in entries if r["number"]==2 and r["group"]=="desk"]
    assert len(pairs)==8
    assert sum(r["full"]["peak"]>r["desk"]["peak"] for r in pairs)==4
    assert sum(r["full"]["clear"]>r["desk"]["clear"] for r in pairs)==7
    for r in entries:
        for role in ("desk","full"):
            a = r[role]
            if a is not None:
                assert np.isclose(a["peak"]-a["start"],a["rise"])
