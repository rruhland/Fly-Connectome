"""CL2070. Reissue the public observations and audit simulated consequences."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch

import numpy as np

from . import passive_turn70_wait as review
from . import passive_turn70_scene as stress, passive_turn70_live as study
from . import sight_play46_report as report, sight_play46_diagnose as diag
from .passive_turn70_live import ROOT, LOCK, N, M, MODES, archive, live, old, setup, optical

ROLES = (*MODES, "paired", "learned")
METHODS = ("strict", "strict_rebound", "paired", "learned", "delay", "turn", "bilateral")
STILL = ROOT/"stationary.json.gz"


def evaluate(trial):
    eye = optical.Observer()
    strict = old.scene.public.legacy.Observer()
    learned = old.learner.Evidence(old.learner.Readout(old.readout()))
    delay = optical.Delay()
    first = dict.fromkeys(METHODS)
    details, packets = [], []
    for j, row in enumerate(trial["rows"]):
        args = row["time"], row["blade"], tuple(report.CLOCK.Frame(**f) for f in row["frames"])
        packets.append(args)
        est, turn = eye.read(*args)
        ref = strict.read(*args)
        assert ref.strict == est and ref.paired == row["evidence"]["paired"]
        earlier = learned.update(row["evidence"])
        flags = (est.engage, est.rebound, ref.paired, earlier["learned"],
                 delay.read(est, ref.paired), turn is not None, turn is not None and turn.wrist_rose)
        for k, flag in zip(METHODS, flags, strict=True):
            if flag and first[k] is None:
                first[k] = j
        if turn:
            details.append(dict(j=j, **asdict(turn)))
    shape = review.timing(packets)
    assert (first["turn"] is None) == ("sampled" not in shape)
    if "sampled" in shape:
        assert shape["sampled"] == packets[first["turn"]][0]
    return dict(first=first, turns=details, hit=trial["first"], case=trial["case"], shape=shape)


def shape_metrics(group):
    turns = [r for r in group if r["first"]["turn"] is not None]
    estimates = [r["shape"] for r in turns if "checked" in r["shape"]]
    delta = [r["discrepancy_mm"] for r in estimates]
    delay = [1000.*(r["checked"]-r["sampled"]) for r in estimates]
    with_time = [r for r in turns if r["second"] is not None and "checked" in r["shape"]]
    leads = {k:[1000.*(r["second"]-r["shape"][k]) for r in with_time]
             for k in ("sampled", "checked")}
    return dict(n=len(group), turns=len(turns), measured=len(estimates),
                second_time_count=len(with_time), lead_ms={k:dist(v) for k,v in leads.items()},
                lead_over_67_133={k:[sum(t>h for t in v) for h in (67,133)] for k,v in leads.items()},
                discrepancy_mm=dist(delta), extra_ms=dist(delay),
                within_5_10=[sum(abs(z)<=t for z in delta) for t in (5,10)],
                earlier_appearance=sum(r["first"]["learned"] is not None and
                    r["first"]["learned"] <= r["first"]["turn"] for r in turns))


def dist(values):
    return np.quantile(values, [.1, .5, .9]).round(4).tolist() if values else None


def stationary():
    supports = archive.load(stress.PATH)
    assert supports["source"] == stress.source()
    summary = {}
    allrows = []
    for name in ("original", "shift", "reversal"):
        rows = []
        for i in range(N):
            if name == "reversal":
                cases = supports["rows"][i]
            else:
                cases = archive.load(old.optics.ROOT/f"{name}-{i}.json.gz")["trials"]
                assert set(cases) == set(old.scene.STAGES[name])
                with patch.object(setup, "SEED", old.scene.SEEDS[name]):
                    _,_,params,law = setup.body(i)
                p = params[2 if name=="shift" else 0]
                arm = old.delivery.sim.Court(p, law)
                passive = setup.c.contacts(arm.advance(np.zeros((1,30,5)), dense=True)[0])
            for case, trial in cases.items():
                assert trial["case"] == case and len(trial["rows"]) == 13
                second = None
                if case in old.scene.POSITIVE:
                    assert passive[0,3] == trial["first"]
                    if len(passive)>1:
                        second = float(passive[1,3])
                rows.append(dict(evaluate(trial), i=i, phase=name, second=second))
        allrows.extend(rows)
        groups = {k:[r for r in rows if r["case"] == k] for k in cases}
        groups["free"] = [r for r in rows if r["case"] in old.scene.POSITIVE]
        groups["negative"] = [r for r in rows if r["case"] not in old.scene.POSITIVE]
        overview = {k:dict(n=len(rs), **{m:sum(r["first"][m] is not None for r in rs)
                    for m in METHODS}) for k,rs in groups.items()}
        for m in METHODS:
            lag = [(r["first"][m]/30-r["hit"])*1000. for r in groups["free"]
                   if r["first"][m] is not None]
            overview["free"][m+"_ms"] = dist(lag)
            overview["free"][m+"_premature"] = sum(t < 0. for t in lag)
        for key, group in groups.items():
            overview[key]["posthoc"] = shape_metrics(group)
        summary[name] = overview
    # Relabel the same history as an unresolved mechanism tracking the passive arc.
    # This is a logical counterexample. No extra histories or statistical weight.
    free = [r for r in allrows if r["case"] in old.scene.POSITIVE]
    summary["indistinguishable"] = dict(n=len(free), **{k:sum(r["first"][k] is not None
                                                              for r in free) for k in METHODS})
    summary["posthoc_free"] = shape_metrics(free)
    assert len(free) == 60 and len(allrows) == 240
    return summary, allrows, supports["cpu"]


class Replay(report.Replay):
    def __init__(self, mode, records):
        super().__init__("paired", records)
        self.public = study.Read(mode)

    def observe(self, obs):
        return self.public.read(obs, super().observe(obs))


def reissue(row, actor, mode):
    with patch.object(report, "Replay", Replay):
        report.reissue(row, actor, mode)
    assert row["mode"] == mode
    times = []
    eye = study.Read(mode)
    strict = old.scene.public.legacy.Observer()
    for k,(t,q,blade,frames,*_) in enumerate(row["log"]):
        packet = tuple(report.CLOCK.Frame(**f) for f in frames)
        e = strict.read(t, blade, packet)
        obs = report.CLOCK.Observation(t,None,q,q,None,None,blade,packet,False,False,True)
        if eye.read(obs, report.replace(e.strict, engage=e.paired)).engage:
            times.append(k)
    assert times == row["confirm"]
    if row["active"]:
        assert row["start"] in times


def records(i):
    earlier = report.load(i)[0]
    group = archive.load(ROOT/f"room-{i}.json.gz")
    assert group["inputs"] == sha256(LOCK.read_bytes()).hexdigest() and group["i"] == i
    sessions = {k:[] for k in MODES}
    for key, mode in MODES.items():
        actor = live.prior.player("curve")
        assert len(group["histories"][key]) == M
        for j,h in enumerate(group["histories"][key]):
            row = group["rows"][h["row"]]
            assert h["before"] == actor.save()
            reissue(row, actor, mode)
            if key != "frozen":
                actor = live.prior.advance(actor, {"reading":row["reading"]})
            assert h["after"] == actor.save()
            sessions[key].append(dict(row, **h, i=i, j=j))
    for key in ("paired", "learned"):
        sessions[key] = earlier[key]
    return sessions, len(group["rows"]), group["cpu"]


def mechanism(i, sessions):
    _,_,params,law = setup.body(i)
    observations = []
    for j,p in enumerate(params):
        still = old.delivery.sim.Court(p, law)
        dense = still.advance(np.zeros((1,60,5)), dense=True)[0]
        passive = setup.c.contacts(dense)
        assert len(passive)
        first = float(passive[0,3])
        second = float(passive[1,3]) if len(passive) > 1 else None
        sub = {}
        for key, history in sessions.items():
            row = history[j]
            d = diag.trace(p, law, row)
            onset = row["start"]/30. if row["active"] else None
            moved = d["first_change"]
            own = row["hits"][1][3] if len(row["hits"]) > 1 else None
            d.update(lag_ms=None if onset is None else (onset-first)*1000.,
                     passive_lead_ms=None if onset is None or second is None else (second-onset)*1000.,
                     lead_ms=None if onset is None or own is None else (own-onset)*1000.,
                     moved_before_passive=bool(moved is not None and second is not None and moved/30. < second),
                     moved_before_own=bool(moved is not None and own is not None and moved/30. < own),
                     moved_ms=None if moved is None or own is None else (own-moved/30.)*1000.,
                     first_command=report.threshold(row, "command"))
            if onset is not None:
                d["initial"] = row["command"][row["start"]][1:4]
            if key in ("turn", "frozen") and (onset is None or onset >= first):
                assert row["hits"][0][2:] == passive[0,2:].tolist() and row["hits"][0][0] == 0.
            sub[key] = d
        observations.append(dict(i=i, j=j, case=sub, passive=passive[:2].tolist()))
    return observations


def outcome(rows, metrics):
    grade = report.base.grade(rows, True)
    grade.update(failures=Counter(m["label"] for m in metrics),
                 moved=sum(m["moved_before_own"] for m in metrics),
                 moved_passive=sum(m["moved_before_passive"] for m in metrics),
                 premature=sum(m["lag_ms"] is not None and m["lag_ms"] < 0. for m in metrics))
    for name in ("lag_ms", "passive_lead_ms", "lead_ms", "moved_ms"):
        values = [m[name] for m in metrics if m[name] is not None]
        grade[name] = dict(n=len(values), p=dist(values),
                           ge_67_133_200=[sum(y>=t for y in values) for t in (67,133,200)])
    for j in range(3):
        sample = [m["contacts"][j] for m in metrics if len(m["contacts"]) > j]
        grade[f"contact{j+1}"] = dict(n=len(sample), **{f:report.base.average([c[f] for c in sample])
                                        for f in ("time_ms", "lift_mm_s", "common_mm", "rise_mm")})
    return grade


def active():
    roles = {k:[] for k in ROLES}
    games = []
    cpu, count = 0., 0
    for i in range(N):
        rows, n, elapsed = records(i)
        cpu += elapsed
        count += n
        games.extend(mechanism(i, rows))
        for k in ROLES:
            roles[k].extend(rows[k])
    phases = dict(all=lambda r:True, first=lambda r:r["j"]==0, later=lambda r:r["j"]>0,
                  moved=lambda r:r["j"]==2, restored=lambda r:r["j"]>2,
                  oblique=lambda r:r["j"]==r["i"]%M,
                  shared=lambda r:all(r["case"][k]["active"] for k in ROLES))
    phases.update({k:(lambda r,v=v:r["i"]//4==v) for v,k in enumerate(("same","early","late"))})
    phases.update({k:(lambda r,v=v:r["i"]%4==v) for v,k in enumerate(("weak","lively","nonlinear","dissipative"))})
    outcomes = {}
    for phase, mask in phases.items():
        ix = [n for n,r in enumerate(games) if mask(r)]
        outcomes[phase] = {k:outcome([rows[n] for n in ix], [games[n]["case"][k] for n in ix])
                           for k,rows in roles.items()}
    changes, events = {}, {}
    for key in ROLES[1:]:
        pairs = zip(roles["turn"], roles[key], strict=True)
        events[key] = [report.branch(a,b) for a,b in pairs]
        changes[key] = report.contrast(roles["turn"], roles[key], events[key])
    assert all(e["at"] is None for e in events["frozen"][::M])
    return dict(phases=outcomes, changes=changes, distinct=count, cpu=cpu,
                reissued=(3+len(MODES))*N*M*report.STEPS), games, events


def main():
    began = process_time()
    assert LOCK.read_text() == study.inputs()
    observed, comparisons, stress_cpu = stationary()
    play, games, branches = active()
    result = dict(study="CL2070", stationary=observed, active=play, stress_cpu=stress_cpu)
    if (ROOT/"opportunity.json.gz").exists():
        from .passive_turn70_opportunity import verify
        result["teacher"] = verify()
    result["report_cpu"] = process_time()-began
    archive.save(STILL, comparisons)
    archive.save(ROOT/"outcomes.json.gz", dict(games=games, branches=branches))
    with (ROOT/"summary.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False, default=lambda x:x.tolist())
        stream.write("\n")


if __name__ == "__main__":
    main()
