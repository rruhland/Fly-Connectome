"""CL2027 assumptions and archive integrity checks."""
import itertools
import json
import numpy as np
import pytest

from scripts.continual import cycle_margin_phase as phase, cycle_margin_disk as disk
from scripts.continual.cycle_margin_disk import flight, model, c, load, commands


def test_dp_matches_brute_with_sign_cost_and_wrap():
    for n in (2,3,4):
        rates = np.array(list(itertools.product(range(-8,9),repeat=n)))
        allowed = (rates.sum(axis=1)==0)&(abs(rates-np.roll(rates,1,axis=1)).max(axis=1)<=4)
        u = rates[allowed]
        payoff = np.random.default_rng(n).normal(size=(10,n,17))
        y,_ = model.maximize(payoff)
        exact = payoff[:,np.arange(n),u+8].sum(axis=2).max(axis=1)
        np.testing.assert_allclose(y,exact,atol=1.e-12)
    with pytest.raises(ValueError):
        model.maximize(np.zeros((1,13,17)))


def test_post_decrease_and_symmetric_model():
    p = model.setup(1,1,"desk")
    for j in (2,3):
        alternative = model.setup(1,j,"desk")
        np.testing.assert_array_equal(p[:168],alternative[:168])
        assert not np.array_equal(p[168:],alternative[168:])
    q = model.setup(1,1,"symmetric")
    for n in (6,8,12):
        matrix = model.mapping(p,n)
        _,rates = model.solve(matrix[[0,2,9]])
        reference = model.command(rates)
        assert abs(reference).max()<=34
        prior = model.earlier.delivery(q,n,"filtered")
        expected = np.array([prior@r.T.ravel() for r in reference])
        observed = model.motions(model.mapping(q,n),rates)
        np.testing.assert_allclose(expected,observed,atol=1.e-11)
        assert np.max(abs(model.motions(matrix,rates)-observed))>.001


def test_continuous_phase_and_curvature():
    for name in ("desk","faster","rigid"):
        p = model.setup(1,1,name)
        n = 8
        item = phase.bound(p,n)
        rates = item["rates"]
        surface = flight.Surface(p,rates)
        t = np.linspace(.00001,.03332,191)
        v,a,jerk = phase.field(p,n,t)
        _,speed,derivative = surface.state(t)
        np.testing.assert_allclose(model.motions(v,rates[None])[0],speed,atol=1.e-11)
        np.testing.assert_allclose(model.motions(a,rates[None])[0],derivative,atol=1.e-10)
        assert np.max(abs(np.diff(derivative)/np.diff(t)))<=jerk+1.e-8
        assert item["window_hi"]<=item["point_hi"]
        assert speed.max()<=item["point_hi"]+1.e-10
        assert abs(surface.z[-1])<1.e-10


def test_ball_law_and_shifted_returns():
    for law in flight.BALLS:
        for n in model.PERIODS:
            v = 9.81*n/60.
            target = flight.demand(n,law)
            u = target["need"]
            assert abs((1.+flight.material(v+u,law))*(v+u)-2.*v)<1.e-10
    assert abs(flight.material(2.,"combined")-.62)<1.e-10
    rows = load("slope.json.gz")["rows"]
    stable = [r for r in rows if r["stable"]]
    assert len(stable)==2 and all(r["variant"]=="faster" for r in stable)
    for r in stable:
        assert r["selected"]["rho"]<1.
        for trial in r["trials"]:
            assert trial["both"]==9
            for a,b in zip(trial["hits"],trial["hits"][1:]):
                assert abs(a[0]+a[5]-b[0])<1.e-12
                assert abs(a[4]-9.81*a[5]-b[3])<1.e-12


def test_single_ball_direct_agreement_and_reissue():
    p = model.setup(1,1,"desk")
    tape = np.zeros((24,5))
    direct = c.Court(p).advance(tape[None],dense=True)
    result = disk.release(p,tape,0,len(tape))
    np.testing.assert_array_equal(result,direct.reshape(-1,26))
    assert len(c.contacts(result))>0
    with pytest.raises(ValueError):
        disk.release(p,tape,10,len(tape))
    for row in load("trim.json.gz")["rows"]:
        example = row["panels"]["original"][1]
        rates = np.asarray(example["rates"])
        issued = commands(rates,row["offset"])
        rate = np.diff(issued,axis=0,prepend=0)
        assert abs(issued).max()<=34 and abs(rate).max()<=8
        assert abs(np.diff(rate,axis=0,prepend=0)).max()<=4
        trial = disk.run(row["variant"],1,row["body"],"combined",rates,example["phase"],
                         offset=row["offset"],nominal=True)["trials"][0]
        np.testing.assert_allclose(trial["hits"],example["trials"][10]["hits"],atol=1.e-11)
        assert trial["both"]==example["trials"][10]["both"]


def test_complete_denominators():
    report = json.loads((model.ROOT/"summary.json").read_text())
    assert len(load("disk.json.gz")["rows"])==23
    assert sum(x["trials"] for x in report["disk"].values())==23*21
    for variant in model.VARIANTS:
        assert len(load(variant+".json.gz")["rows"])==16
        assert len(report["reissue"][variant])==8
    for variant,count in (("desk",26),("faster",78)):
        assert report["capacity"][variant]["point"]["weak"]["best"]<1.
        panels = report["trim"][variant]["panels"]
        for row in panels.values():
            assert row["all"]["trials"]==126 and row["center"]["trials"]==42
        assert panels["original"]["all"]["both"]["through"][-1]==count
        assert panels["weak"]["all"]["both"]["through"][-1]==0
