"""CL2085 fixed-history comparisons and independent grading of responsive branches."""
from collections import Counter
from statistics import mean, median

from . import ready_transfer85 as policy
from .ready_flex67_build import envelope


def without_history(record):
    """Sensitivity only. Drop all side marks preceding the first synthetic exchange."""
    start = record["exchanges"][0]["start"]
    skip = sum(s["stamp"] <= start for s in record["samples"])
    return dict(record, start=start, samples=record["samples"][skip:], marks=record["marks"][skip:],
                table_processing=record["table_processing"][skip:],
                onset=dict(record["onset"], wrist=record["onset"]["wrist"][skip:]),
                summary=dict(record["summary"], captures=len(record["samples"])-skip))


def absolute_clock(record, index):
    """A separate numerical stress. Preserve the batch identity of every mark."""
    shift = 2592099.5+4*index
    keys = ("start", "sampled", "sensed", "chosen", "before_write", "ack")
    return dict(record, start=shift-.45,
                active=None if record["active"] is None else record["active"]+shift,
                exchanges=[dict(x, **{k:x[k]+shift for k in keys}) for x in record["exchanges"]],
                samples=[dict(x, sampled=x["sampled"]+shift, stamp=x["stamp"]+shift)
                         for x in record["samples"]],
                table_processing=[[a+shift, b+shift, c] for a,b,c in record["table_processing"]],
                onset=dict(record["onset"], wrist=[None if x is None else [v+shift for v in x]
                                                   for x in record["onset"]["wrist"]]))


def audit(row, raw, posture, model, errors, frozen=False):
    """Never supply these simulation-only expected values to the portable model."""
    policy.verify_simulation(row, posture=posture, model=model)
    def check(label, got, want):
        if isinstance(want, list):
            for a,b in zip(got,want,strict=True):
                check(label,a,b)
        elif want is None:
            assert got is None
        else:
            error = abs(got-want)
            assert error < 1e-8, (label, error)
            errors[label] = max(error, errors.get(label, 0.))
    for s,p,(t,q,u,blade,frames,on,ended,reason) in zip(
            row.attempt.steps, row.proposals["carry"], raw["log"], strict=True):
        o = s.observation
        assert (o.time,list(o.q),list(o.ref),list(o.blade)) == (t,q,u,blade)
        for f,expected in zip(o.frames, frames, strict=True):
            for name,v in expected.items():
                observed = getattr(f,name)
                assert (list(observed) if isinstance(observed,tuple) else observed) == v
        assert (p.enabled,p.ended,p.reason) == (on,ended,reason)
    check("lateral",row.velocity,raw["measured_lateral"])
    if raw["reading"] is None:
        assert not row.arcs
    else:
        check("arcs", [*row.arcs, *((0.,)*6,)*(3-len(row.arcs))], raw["reading"]["arcs"])
        check("lag", row.lag, raw["reading"]["lag"])
    for key,state in (("before",row.before),("after",row.before if frozen else row.after)):
        x = state.curve
        saved = raw[key]
        assert x.count == saved["count"]
        a,b,c = x.matrix
        check("matrix", [[a,b],[b,c]],saved["information"])
        check("rhs", x.rhs,saved["rhs"])
        check("body", x.body,saved["body"])
        if posture:
            stage = state.stage
            check("posture", [stage.count,stage.incoming,stage.residual],
                  raw["trace" if key=="before" else "retained"])


def history(rows, reference, model, *, posture=False, frozen=False):
    memory = unanchored = short = policy.Memory()
    clocked = policy.Session(model)
    reports, tapes, errors = [], [], {}
    for i,raw in enumerate(rows):
        assert raw["j"] == i
        record = envelope(raw)
        row = policy.replay(record,model,memory,reference=reference)
        audit(row,raw,posture,model,errors,frozen)
        tapes.append(record)
        d = row.report(model)
        if not frozen:
            memory = row.after
            if posture:
                # Independently treating each held target as zero loses the
                # absolute brake and changes the deflection residual.
                test = policy.replay(record,model,unanchored)
                unanchored = test.after
                d["missing_reference"] = test.report(model)["changed_vs_issue"]
                d["posture_mismatch"] = test.before.stage.propose(model) != row.observed
            else:
                test = clocked.consume(absolute_clock(record,i))
                d["shifted_clock"] = test.report(model)["changed_vs_issue"]
                assert [p.enabled for p in row.proposals["carry"]] == [
                    p.enabled for p in test.proposals["carry"]]
            d["prestart"] = sum(v["stamp"]<=record["exchanges"][0]["start"] for v in record["samples"])
            trim = policy.replay(without_history(record),model,short,reference=reference)
            short = trim.after
            d["short_active"] = any(p.enabled for p in trim.proposals["carry"])
            d["short_update"] = short.curve.count > trim.before.curve.count
        reports.append(d)
    return reports, tapes, errors


def summarize(reports):
    totals = Counter()
    for r in reports:
        for k in ("reads","active","overlap","changed_vs_issue","changed_vs_first","changed_vs_frozen",
                  "short_active","short_update","prestart","posture_mismatch","shifted_clock","missing_reference"):
            if k in r:
                totals[k] += int(r[k])
        totals["active_offers"] += bool(r["active"])
        totals["curve_updates"] += r["next_updates"] > r["prior_updates"]
        totals["posture_updates"] += r["next_posture_updates"] > r["prior_posture_updates"]
        totals["changed_from_first"] += r["posture_before"]["carry"] != r["posture_before"]["first"]
        totals["changed_from_prior"] += r["posture_before"]["carry"] != r["posture_before"]["frozen"]
        for k in ("shifted_clock","missing_reference"):
            if k in r:
                totals[k+"_offers"] += bool(r[k])
    later = [r["prior_bias_error_mm_s"] for r in reports
             if r["prior_posture_updates"] and r["prior_bias_error_mm_s"]]
    scores = {key:round(mean(x[key] for x in later),4) for key in later[0]} if later else {}
    return dict(totals, offers=len(reports), later=len(later), later_mae_mm_s=scores)


def stats(rows):
    scores = [v["combined"] for v in rows]
    return dict(offers=len(scores), waits=sum(not r["active"] for r in rows),
                late=sum(r["late"] for r in rows), median=median(scores), best=max(scores),
                reach=[sum(x >= k for x in scores) for k in (1,2,3,4,8)],
                power=sum(scores), held_counts=mean(r["coast"] for r in rows),
                **{key:[mean(group) for group in zip(*(r[key] for r in rows),strict=True)]
                   for key in ("issued","measured")})


def paired(a, b):
    assert [(r["room"],r["j"]) for r in a] == [(r["room"],r["j"]) for r in b]
    def comparison(threshold):
        rooms = Counter()
        gained = lost = 0
        for x,y in zip(a,b,strict=True):
            d = int(x["combined"]>=threshold)-int(y["combined"]>=threshold)
            gained += d > 0
            lost += d < 0
            rooms[x["room"]] += d
        return dict(gained=gained, displaced=lost, net=gained-lost,
                    omitted=gained-lost-max(0,max(rooms.values())), rooms=rooms)
    return dict(starts_changed=sum(x["start"]!=y["start"] for x,y in zip(a,b)),
                command_changed=sum(x["command"]!=y["command"] for x,y in zip(a,b)),
                reach=[comparison(k) for k in (1,2,3,4,8)])


def divergence(x,y):
    """Independent fixed-posture worlds. Compare feedback only at a common prefix."""
    assert x["stance"] == y["stance"] == [0,0,0]
    first = next((i for i,(a,b) in enumerate(zip(x["command"],y["command"],strict=True)) if a!=b),None)
    if first is None:
        assert x["log"] == y["log"] and x["combined"] == y["combined"]
        return
    assert x["log"][:first+1] == y["log"][:first+1]
    sensor = next((i for i,(a,b) in enumerate(zip(x["log"],y["log"])) if a[1]!=b[1]),None)
    assert sensor is None or sensor > first
    return dict(room=x["room"],offer=x["j"]+1,read=first+1, measured_read=sensor+1 if sensor else None,
                power=[x["combined"],y["combined"]], previous=x["command"][first-1][1:4],
                carry=x["command"][first][1:4],frozen=y["command"][first][1:4])


def responsive(groups):
    a, b = groups["neutral"],groups["reset"]
    changes = [d for x,y in zip(a,b,strict=True) if (d:=divergence(x,y))]
    def by_phase(rows):
        return dict(all=stats(rows), first=stats([r for r in rows if not r["j"]]),
                    later=stats([r for r in rows if r["j"]]))
    def marks(rows):
        def count(subset):
            return [sum(v) for v in zip(*subset,strict=True)]
        return dict(all=count([p for r in rows for p in r["pairing"]]),
                    initial=count([r["pairing"][0] for r in rows]))
    return dict(scores={k:by_phase(rows) for k,rows in groups.items()},
                comparisons={k+"_"+v:paired(groups[k],groups[v]) for k,v in
                             (("neutral","reset"),("carry","neutral"),("carry","old_carry"),
                              ("neutral","old_neutral"))},
                marks={k:marks(groups[k]) for k in ("neutral","reset","carry")}, changes=changes)
