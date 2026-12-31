"""CL2066 public forecast and intervention boundaries."""
import json

import numpy as np

from scripts.continual import rival_retarget66 as player
from scripts.continual import rival_retarget66_read as records
from scripts.continual import rival_retarget66_score as grade


def cue():
    return np.array([.14, 1.05, .42, .04, -3.4, .32])


def samples():
    return [[.1, .13, 1.08, .18, -4.63, -2.26], None, [.11, -.04, .99, .18, -4.97, -2.84],
            None, [.12, -.20, .89, .18, -4.58, .20]]


def test_prefix_does_not_mutate_or_consult_future():
    data = samples()
    old = data[-1].copy()
    f = cue()
    estimate = player.glimpse(f, data)
    assert estimate is not None and data[-1] == old
    assert player.glimpse(f, data[:-1]) is None
    for a, b in zip(estimate, player.glimpse(f, data+[None])):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(f, cue())


def test_filter_limits_early_reversal_and_preserves_clean_read():
    f = cue()
    data = samples()
    original = player.transit.glimpse(f, data)
    assert player.glimpse(f, data)[0][1] > original[0][1]+.1
    data[-1][-1] = -3.2
    np.testing.assert_array_equal(player.glimpse(f, data)[0], player.transit.glimpse(f, data)[0])
    assert player.glimpse(f, [None]*5) is None


def test_only_late_eligible_inbound_writes():
    model = player.transit.Readout()
    result = player.Observation(cue())
    for x in samples():
        result.read(x)
    assert result.key is not None
    assert not result.teach(model)
    result.read([.1, -.79, .86, .1, -3.71, 1.73])
    result.read([.1, -1.32, 1.22, .1, -3.3, .19])
    assert not result.teach(model)
    result.read([.1, -1.36, 1.23, .1, -3.22, .11])
    assert result.teach(model) and model.n == 1
    prior = result.target
    result.read([.3, -1.4, 1.21, .2, -3.1, .1])
    assert result.target is prior


def test_continuity_limits_and_no_change():
    f = cue()
    rng = np.random.default_rng(17)
    bank = (rng.normal(size=(50, 6)), rng.normal(size=(50, 11)))
    home = np.zeros(5)
    limits = np.array([[.06]*5, [-2.]*5, [2.]*5])
    ordinary = rng.uniform(-.8, .8, (46, 5))
    for fallback in (None, f, f*np.nan):
        assert player.revise(bank, home, limits, ordinary, f, fallback)[0] is ordinary
    for dt in [0., .02, .025, .05]:
        target = f.copy()
        target[2] += dt
        u, w = player.revise(bank, home, limits, ordinary, f, target)
        assert abs(u).max() <= .8
        np.testing.assert_array_equal(u[:4], ordinary[:4])
        if dt == .025:
            assert 0. < w < 1.


def test_best_removed_by_game_not_arrival():
    def result(win):
        return dict(grades=[dict(hit=True, win=win)]*3)
    rows = [dict(index=[i, 0, j], panel="carry", roles=dict(a="a", b="b"),
                 results=dict(a=result(yes), b=result(not yes))) for i, j, yes in
             [(1, 1, True), (1, 2, True), (2, 1, False)]]
    changes = grade.changes(rows, "a", "b")
    assert changes["net"] == [0, 1, 1] and changes["less_best"] == [0, -1, -1]
    assert changes["displaced"] == [["carry", 2, 0, 1]]


def test_archive_prediction_coverage():
    record = json.loads(records.EVIDENCE.read_text())
    assert record["combined"]["n"] == 200
    for panel in record["panels"].values():
        n = record["practice"][0]
        for r in panel:
            assert n == r["before"]
            n += int(r["write"])
            if r["write"]:
                assert r["observed"] > player.K and r["teacher"] is not None


def test_gate_rejects_displaced_prior_win_and_learning_tie():
    def effect():
        return dict(net=[0, 7, 4], less_best=[0, 6, 3], lost=[0, 0, 0], against_archive={"lost":[0, 0, 0]})
    provisional = dict(n=200, roles=dict(carry=effect(), fixed=dict(total=[184, 169, 160])),
                      motion={k:dict(measured={"jerk":1.}) for k in ("carry", "fixed")},
                      controls=dict(frozen=effect(), raw=effect()), clearance=dict(carry=dict(negative=0)))
    copies = {k:provisional for k in ("earlier", "next")}
    assert grade.gate(provisional, copies, True)["pass_motor"]
    provisional["roles"]["carry"]["against_archive"]["lost"][1] += 1
    provisional["controls"]["frozen"]["less_best"][1] = 0
    result = grade.gate(provisional, copies, True)
    assert not result["pass_motor"] and not result["update"]


def test_crossed_models_reproduce_the_original_arms():
    optical = json.loads((records.ROOT/"optical.json").read_text())
    comparison = json.loads(records.EVIDENCE.read_text())
    assert optical["cases"] == 200
    for name in ("standard", "carry"):
        assert optical["mae"][name] == comparison["combined"]["total"][name]["mae"]


def test_late_hand_over_generalizes_the_earlier_rate_transition():
    from scripts.continual import rival_retarget66_rise as rise
    old = np.zeros((46,5))
    new = np.full((46,5),.05)
    np.testing.assert_array_equal(rise.transition(old,new,4,30), player.handover(old,new,30))
    actual = rise.transition(old,new,19,34)
    np.testing.assert_array_equal(actual[:19], old[:19])
    np.testing.assert_allclose(actual[:31].sum(0), new[:31].sum(0))
    np.testing.assert_array_equal(actual[31:], new[31:])


def test_reversal_requires_an_unbroken_upward_run():
    from scripts.continual import rival_retarget66_rise as rise
    turn = rise.Turn(cue())
    b = [.1,-.68,.93,.1,-3.2,1.75]
    for reading in [None,None,None,None,samples()[2],b,b,None,b,b]:
        assert turn.read(reading) is None
    key = turn.read(b)
    assert key is not None and key[2].shape == (28,)
    assert turn.k == 10
    assert turn.read(b) is None and turn.k == 10


def test_rise_protects_downward_changes_and_accepts_gross_time_changes():
    from scripts.continual import rival_retarget66_rise as rise
    f = cue()
    f[5] = 1.1
    g = f.copy()
    g[1] -= .03
    assert rise.height(f, g) == 0.
    assert rise.height(f, g, True) > .5
    g[2] += .1
    assert rise.urgent(f, g) == 1.


def test_current_adapter_revises_command_four_and_learns_once_after_observation(monkeypatch):
    from scripts.continual import rival_retarget66_current as live
    limits = np.array([[.06]*5, [-2.]*5, [2.]*5])
    ordinary = np.zeros((46,5))
    def change(bank, home, limits, old, active, prediction, k, **kw):
        assert k == 4 and prediction is not None
        result = old.copy()
        result[k:] = .1
        return result, 1.
    monkeypatch.setattr(live.prior.rise, "change", change)
    later = [[.1, -.79, .86, .1, -3.71, 1.73], [.1, -1.32, 1.22, .1, -3.3, .19],
             [.1, -1.36, 1.23, .1, -3.22, .11]]
    for write in (True, False):
        memory = live.Memory(write)
        before = memory.signature()
        stream = live.Stream("early", None, np.zeros(5), limits, "wait", cue(), 5, 0.,
                             memory.map, update=write)
        for k, packet in enumerate([*samples(), *later, None]):
            actual = stream.step(packet, np.zeros(5), ordinary)
            np.testing.assert_array_equal(actual, 0. if k < 4 else .1)
            assert stream.k == k+1
            assert memory.map.n == int(write and k>=7)
        assert (memory.signature() != before) == write


def test_transfer_requires_retentive_gain_after_removing_one_game():
    from scripts.continual import rival_retarget66_transfer as measured
    row = dict(less_best=[0, 1, 1], lost=[0, 0, 0], net=[0, 2, 2])
    comparison = dict(roles={"cold":row}, controls={"raw":row},
                      motion={k:{"measured":{"jerk":1.}} for k in measured.PAIR},
                      clearance={"cold":{"negative":0}})
    assert all(measured.gates(comparison).values()) and measured.update(comparison)["raw"]
    row["less_best"][1] = 0
    assert not measured.gates(comparison)["robust"] and not measured.update(comparison)["raw"]
    row["less_best"][1] = 1
    row["lost"][1] = 1
    assert not measured.gates(comparison)["retained"] and not measured.update(comparison)["raw"]


def test_locked_timing_and_frozen_reissue():
    from scripts.continual import rival_retarget66_transfer as measured
    early = json.loads(measured.overview.SUMMARY.read_text())["early"]["total"]["roles"]["cold"]
    final = json.loads(measured.OUTPUT.read_text())
    assert final["timing"]["changed_movements"]["cold"] > 0
    assert final["development"]["roles"]["cold"]["saved"] == early["saved"]
    assert final["development"]["roles"]["cold"]["displaced"] == early["displaced"] == []
    assert final["transfer"]["roles"]["cold"]["total"] == [49,45,43]
    proof = json.loads((records.ROOT/"exact-reissue.json").read_text())["report"]
    assert proof["cold"] == proof["cold_high"]
    assert proof["frozen_high"]["signature"] == proof["raw_high"]["signature"]
    assert proof["cold"]["signature"]["updates"] == 51
    assert proof["frozen_high"]["signature"]["updates"] == 0
