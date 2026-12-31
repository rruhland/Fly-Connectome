"""Check CL2092 reissuance and independently replay response and hold from receipts."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import gzip
import json
from statistics import median
from time import process_time

import numpy as np

from . import ready_clock92_panel as panel
from .ready_clock92_panel import ROOT,sim,active,source,physics


def plain(obj):
    return json.loads(json.dumps(obj,allow_nan=False))


def check(params,route):
    """Reconstruct body using only issued reference and acknowledgment time."""
    record = route["record"]
    field = physics.Field(params)
    end = record["terminal_feedback"]
    for row in record["exchanges"]+([end] if end else []):
        encoder,_ = field.read(max(0.,row["sampled"]))
        expected = params[:5]+np.r_[0.,np.rint(encoder),0.]*sim.TICK
        assert expected.tolist()==row["q"][:5]
        if row.get("wrote") or row.get("retained"):
            pitch = active.base.counts(row["issued"][:5],record["home"])[1:4]
            field.receive(row["ack"],pitch)
    grade = sim.grade(field,record,route["until"])
    assert all(route[k]==v for k,v in grade.items())
    last = route["until"]
    for t,stamp,done,face in route["tail"]:
        assert last<=stamp<=done<=t<=route["until"]+.5
        assert face is None or len(face)==2
        last = stamp
    return field.samples[1:1+grade["markers"],physics.rig.c.Q].copy()


def validate(routes,params,model,frozen):
    history = active.Curve()
    dense = []
    for j,(route,p) in enumerate(zip(routes,params,strict=True)):
        assert not route["blocked"] and route["j"]==j and plain(asdict(history))==route["before"]
        data = route["record"]
        if data is None:
            assert route["end"]=="missing registration" and route["before"]==route["after"]
            route.update(power=0,active=False,tail=[],held=0.,motion=[[0.]*4]*2,
                         reasons=["missing registration"],stream={},issued=[],start=None)
            dense.append(np.empty((0,5)))
            continue
        replay = active.replay(data,model,history)
        sim.verify(replay)
        dense.append(check(p,route))
        old = active.policy.replay(data,model,active.policy.Memory(curve=history))
        legacy = old.proposals["carry"]
        if not replay.gaps:
            assert replay.proposals==legacy and old.after.curve==replay.memory
        if not frozen:
            history = replay.memory
        assert plain(asdict(history))==route["after"] and replay.reasons==route["reasons"]
        steps = replay.attempt.steps
        waiting = [s.observation for s in steps if s.receipt and not s.observation.active]
        on = [s for s in steps if s.receipt and s.observation.active]
        retained = [(a,b) for a,r,b in replay.attempt.transitions() if r.retained]
        route["stream"] = dict(reads=len(replay.proposals),active=len(on),waiting=len(waiting),
            waiting_frames=sum(len(o.frames) for o in waiting),gap=replay.gaps,
            waiting_blank=sum(not o.frames for o in waiting),waiting_multiple=sum(len(o.frames)>1 for o in waiting),
            measurements=len(steps),terminal=int(steps[-1].receipt is None),retained=len(retained),
            moved_after_retained=sum(any(active.base.counts(b.q,a.q)) for a,b in retained),
            old_active=sum(p.enabled for p in legacy),old_update=int(old.after.curve.count>old.before.curve.count),
            extended=route["extended"],substituted_timing=route["substituted_timing"])
        route["issued"] = [active.base.counts(s.receipt.issued,data["home"]) for s in on]
    return dense


def contrast(rows,prior):
    delta = []
    actions = 0
    opening = 0
    timing = []
    by_room = Counter()
    changes = []
    for a,b in zip(rows,prior,strict=True):
        i,j = a["i"],a["j"]
        assert (i,j)==(b["i"],b["j"])
        actions += a["issued"]!=b["issued"]
        opening += a["active"]!=b["active"]
        if a["active"] and b["active"]:
            timing.append(abs(a["start"]-b["start"])*1000.)
        change = a["power"]-b["power"]
        by_room[i] += change
        delta.append(change)
        if change:
            changes.append([i,j,a["power"],b["power"]])
    return dict(changed_sequences=actions,changed_opening=opening,
        shifted_opening=sum(t>1.e-5 for t in timing),mean_opening_shift_ms=np.mean(timing).item(),
        net=sum(delta),gained=sum(max(0,d) for d in delta),lost=sum(max(0,-d) for d in delta),
        wins=sum(x>0 for x in delta),losses=sum(x<0 for x in delta),
        by_room=list(by_room.values()),omit_best=sum(delta)-max(by_room.values()),changes=changes)


def causal(trained,control,learned_q,fresh_q):
    """Locate the first issue change with an identical public history."""
    changed = []
    for a,b,q,z in zip(trained,control,learned_q,fresh_q,strict=True):
        assert a["start"]==b["start"]
        if a["issued"]==b["issued"]:
            assert a["power"]==b["power"]
            continue
        assert a["j"]>0 and a["before"]["count"]>0
        old = active.reader.parse(b["record"])
        new = active.reader.parse(a["record"])
        for n,(s,t) in enumerate(zip(new.steps,old.steps)):
            assert s.observation==t.observation
            if s.receipt.issued!=t.receipt.issued:
                break
            assert s.receipt==t.receipt
        else:
            raise AssertionError("Divergence without a changed issue")
        ms = s.observation.time+a["record"]["exchanges"][0]["sampled"]
        common = min(len(q),len(z))
        physical = np.flatnonzero(np.any(q[:common]!=z[:common],axis=1))
        encoded = np.flatnonzero(np.any(np.rint(q[:common])!=np.rint(z[:common]),axis=1))
        measured = any(x.observation.q!=y.observation.q and
                       x.observation.time==y.observation.time for x,y in zip(new.steps[n+1:],old.steps[n+1:]))
        changed.append(dict(room=a["i"],offer=a["j"],read=n+1,at_ms=round(ms*1000.,3),
            physical=bool(len(physical)),rounded_dense=bool(len(encoded)),sampled=measured,
            current=a["power"],fresh=b["power"]))
    return dict(changed=len(changed),measured=sum(d["sampled"] for d in changed),
        rounded_dense=sum(d["rounded_dense"] for d in changed),physical=sum(d["physical"] for d in changed),
        issued=changed)


def power(rows):
    s = [r["power"] for r in rows]
    return dict(n=len(s),median=median(s),total=sum(s),peak=max(s),
                reached={str(k):sum(t>=k for t in s) for k in (1,2,3,4,8)},
                active=sum(r["active"] for r in rows),
                updated=sum(r["after"]["count"]-r["before"]["count"] for r in rows))


def summary(rows):
    stream = Counter()
    for row in rows:
        stream.update(row["stream"])
    return dict(all=power(rows),first=power([r for r in rows if not r["j"]]),
        later=power([r for r in rows if r["j"]]),stream=stream,end=Counter(r["end"] for r in rows),
        reasons=Counter(reason for r in rows for reason in r["reasons"]),
        mean_movement=np.mean([r["motion"] for r in rows],axis=0).tolist(),
        mean_held=np.mean([r["held"] for r in rows]).item(),max_held=max(r["held"] for r in rows),
        tail=sum(len(r["tail"]) for r in rows),visible=sum(f[3] is not None for r in rows for f in r["tail"]))


def verify_scenes(scenes,model):
    table = {}
    for key,rows in scenes.items():
        table[key] = Counter(r["end"] for r in rows)
        for r in rows:
            if r["blocked"]:
                assert r["record"] is None and r["end"]=="false cue"
            else:
                assert r["end"]=="no cue"
                row = active.replay(r["record"],model,active.Curve())
                sim.verify(row)
                assert row.memory.count==0 and not any(p.enabled for p in row.proposals)
    witness = json.load(gzip.open(ROOT/"supported.json.gz"))
    for w,r in zip(witness,scenes["carry"],strict=True):
        if w is None:
            assert not r["blocked"]
            continue
        assert r["blocked"] and w["until"]==r["until"] and not w["reads"][-1]["receipt"]
        actor = active.Actor(model,active.Curve())
        for i,row in enumerate(w["reads"]):
            x = row["observation"]
            frames = tuple(active.reader.Frame(**f) for f in x.pop("frames"))
            obs = active.reader.Observation(frames=frames,**x)
            p = actor.predict(obs)
            assert p.enabled==(i==len(w["reads"])-1)
            if row["receipt"]:
                receipt = active.reader.Receipt(**row["receipt"])
                assert not receipt.wrote and not receipt.retained and receipt.issued==obs.ref
                actor.accept(receipt)
    table["simultaneous_free_start"] = sum(w and w["until"]==w["free_start"] for w in witness if w)
    table["observably_distinct_before_proposal"] = sum(w["first_different_read"]<len(w["reads"])
                                                          for w in witness if w and w["first_different_read"])
    return table


def study(mode,model,checks):
    groups = {k:[] for k in panel.MODES[mode]}
    rooms = []
    scenes = {}
    for i in range(panel.ROOMS[mode]):
        data = json.load(gzip.open(ROOT/f"{mode}-{i}.json.gz"))
        assert data["mode"]==mode and data["i"]==i and data["pins"]==checks
        params,_,_ = source.play.practice.prepare(mode+"-same",i)
        measured = {}
        for k,rows in data["groups"].items():
            measured[k] = validate(rows,params,model,k=="frozen")
            groups[k].extend(rows)
        rooms.append(causal(data["groups"]["ready"],data["groups"]["frozen"],measured["ready"],measured["frozen"]))
        if data["scenes"]:
            scenes = verify_scenes(data["scenes"],model)
        print(mode,i,flush=True)
    contrasts = {}
    for pair in ("roll-batch","skip-roll","paced-roll","receipt-paced","ready-receipt","ready-roll",
                 "ready-batch","ready-frozen"):
        a,b = pair.split("-")
        if a in groups and b in groups:
            contrasts[pair] = contrast(groups[a],groups[b])
    return dict(groups={k:summary(rows) for k,rows in groups.items()},paired=contrasts,scenes=scenes,
                learner={k:sum(room[k] for room in rooms) for k in rooms[0] if k!="issued"},
                differences=[r for room in rooms for r in room["issued"]])


def desk():
    from itertools import pairwise
    rows,m,h = sim.clocks()
    marks = list(csv.DictReader(sim.blob(sim.SOURCE+"optical.csv").decode().splitlines()))
    def stats(values):
        return [round(1000*x,4) for x in (min(values),median(values),max(values))]
    data = sum(rows.values(),[])
    return dict(feedback=len(data),optical=len(marks),before=sum(float(r["read_ms"])<0 for r in marks),
        intervals=stats([b[0]-a[0] for series in rows.values() for a,b in pairwise(series)]),
        duration=stats([r[1] for r in data]),sample_to_ack=stats([sum(r[2:6]) for r in data]),
        stages_ms={str(k):[round(x*1000.,4) for x in v] for k,v in m.items()},source=h)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Require assertions")
    start = process_time()
    model = panel.settings()
    checks = panel.pins()
    output = dict(pins=checks,desk=desk())
    for mode in panel.MODES:
        output[mode] = study(mode,model,checks)
    path = ROOT/"summary.json"
    data = (json.dumps(output,indent=2,allow_nan=False,sort_keys=True)+"\n").encode()
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    assert path.read_bytes()==data
    print(round(process_time()-start,2))


if __name__=="__main__":
    main()
