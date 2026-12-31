"""CL2005. Cluster by original history including shared switch interventions."""
from hashlib import sha256
from time import process_time

import numpy as np

from . import small_excursion_report as single
from . import small_retain_panel as panel
from .small_retain_panel import ROOT, earlier, pilot
from .small_retain_trial import c, original

motion = single.motion
LEVELS = single.LEVELS


def enrollments(name, roster):
    group = np.array(roster["groups"])
    yield "all", np.ones(len(group), dtype=bool)
    if name=="change":
        for kind in ("arm", "ball", "both"):
            yield kind, np.asarray(roster["change"])==kind
        return
    fitted = np.isin(group, earlier.FITTED)
    yield "fitted", fitted
    yield "other", ~fitted
    yield "weak_fitted", np.isin(group, ("weak", "slow_weak"))
    for key in np.unique(group):
        yield str(key), group==key


def intervals(name, count):
    index = np.arange(count)
    yield "whole", index>=0
    yield "first", index==0
    yield "after", index>0
    if name=="change":
        for k, key in enumerate(("original", "changed", "restored")):
            yield key, index//3==k
            yield key+"_first", index==3*k
            yield key+"_later", (index//3==k)&(index>3*k)


def reissue(params, observations, name, mode):
    """Prepare state only on the first release. Verify all reissued movement."""
    count, offers, _ = params.shape
    pulse = mode not in ("prior", "stationary")
    flat = params.reshape(count*offers, -1)
    base = c.Court(original.changed_response(flat) if pulse and name=="lag" else flat)
    if pulse:
        start, _, _ = single.setup.prepare(params[:, 0], single.fit.work.selected())
        base.start[::offers] = start.start
        base._data[::offers] = start._data
    return single.replay(base, observations)


def aggregate(scores, clusters, interval):
    per_history = scores.sum(axis=1)
    _, ids = np.unique(clusters, return_inverse=True)
    totals = np.bincount(ids, weights=per_history).astype(int)
    detail = dict(net=totals.sum(), omit_best=totals.sum()-totals.max(), higher=(totals>0).sum(),
                  lower=(totals<0).sum(), per_history=totals)
    if interval:
        sample = np.random.default_rng(200550).choice(totals, (10000, len(totals))).sum(axis=1)
        detail["interval"] = np.quantile(sample, [.025, .975])
    return detail


def paired(a, b, clusters, interval):
    out = {}
    for metric in ("power", "strict"):
        x, y = a[metric], b[metric]
        first, other = (v[:, :, None]>=LEVELS for v in (x, y))
        out[metric] = dict(aggregate(x-y, clusters, interval),
                           gained=(first&~other).sum(axis=(0, 1)), lost=(other&~first).sum(axis=(0, 1)))
    return out


def summarize(group, mask, v, *, detail):
    record = single.audit.summary(group)
    record.update(total50=sum(r["strict"] for r in group), late=sum(r["late"] for r in group),
                  distribution=np.bincount([r["power"] for r in group]),
                  updates=sum(r["before"]["count"]<r["after"]["count"] for r in group),
                  memory=sum(r["before"]["count"]>0 for r in group),
                  state=np.mean([r["state"] for r in group], axis=0))
    if detail:
        record.update(hold=motion.summary(v, mask), commanded=single.moving(v["full_command"][mask]),
                      feedback=single.moving(v["full_feedback"][mask]))
    return record


def compare(name, games, roster):
    params = np.asarray(roster["params"])
    n, offers, _ = params.shape
    cluster = np.arange(n)//(3 if name=="change" else 1)
    index = np.arange(n*offers).reshape(n, offers)
    flat = {k:[row for g in v for row in g] for k, v in games.items()}
    counts = {k:{field:np.array([r[field] for r in rows]).reshape(n, offers)
                 for field in ("power", "strict", "active")} for k, rows in flat.items()}
    tapes = {k:reissue(params, rows, name, k) for k, rows in flat.items()}
    matchups = [("both", k) for k in games if k!="both"]
    matchups.extend(("material", k) for k in ("frozen", "wrong", "prior") if k in games)
    if "stationary" in games:
        matchups.append(("prior", "stationary"))
    result = {}
    for group, history in enrollments(name, roster):
        out = {}
        for stage, times in intervals(name, offers):
            scope = np.ix_(history, times)
            selected = index[scope].ravel()
            mask = np.zeros(n*offers, dtype=bool)
            mask[selected] = True
            detail = group in ("all", "fitted", "weak_fitted", "other") and stage in ("after", "whole")
            scores = {k:summarize([v[i] for i in selected], mask, tapes[k], detail=detail)
                      for k,v in flat.items()}
            pairs = {}
            for a,b in matchups:
                x,y = ({k:v[scope] for k,v in counts[u].items()} for u in (a, b))
                records = paired(x, y, cluster[history], detail)
                if detail and b in ("material", "prior", "frozen"):
                    records["match"] = motion.speed_match(tapes[a], tapes[b], mask)
                    diff = (tapes[a]["u"]!=tapes[b]["u"]).any(axis=2)
                    records["changed"] = (mask&diff.any(axis=1)).sum()
                pairs[f"{a}-{b}"] = records
            out[stage] = dict(scores=scores, differences=pairs)
        out["by_offer"] = {k:{q:v[history].sum(axis=0) for q,v in seq.items()}
                           for k, seq in counts.items()}
        result[group] = out
    return result


def restart(base, held):
    results = {}
    for k, new in held.items():
        old = base[k][:len(new)]
        assert [g[0] for g in old]==[g[0] for g in new]
        def scores(g):
            return {metric:np.asarray([[r[metric] for r in rows[1:]] for rows in g])
                    for metric in ("power", "strict")}
        x, y = scores(new), scores(old)
        results[k] = dict(paired(x, y, np.arange(len(new)), True),
                          sustained=x["power"].sum(), reset=y["power"].sum())
    return results


def timing_errors(archive, roster):
    """Calibration against the observed lag from the common first movement."""
    initial = np.asarray(archive["calibration"])
    traces = [g[0]["reading"] for g in archive["games"]["both"]]
    true = np.asarray([np.nan if value is None or value["lag"] is None
                       else pilot.trial.public.curve.lag(value["lag"]) for value in traces])
    result = {}
    for group, mask in enrollments("steady", roster):
        eligible = mask & np.isfinite(true)
        trial = true[eligible]
        estimates = {}
        for label, values in (("calibration", initial), ("wrong", np.roll(initial, 3)),
                              ("neutral", np.zeros(len(initial)))):
            err = values[eligible]-trial
            estimates[label] = dict(mae=np.mean(abs(err)) if len(err) else None,
                                    bias=np.mean(err) if len(err) else None)
        result[group] = dict(n=eligible.sum(), prediction=estimates)
    return result


def main():
    start = process_time()
    if panel.pins()!=panel.LOCK.read_text():
        raise ValueError("Inputs changed")
    rosters = earlier.load(ROOT/"roster.json.gz")
    baseline = earlier.load(ROOT/"pilot.json.gz")
    cpu = dict(pilot=baseline["cpu"])
    results = {}
    records = {}
    for name in panel.MODES:
        data = earlier.load(ROOT/f"{name}.json.gz")
        if data["lock"]!=sha256(panel.LOCK.read_bytes()).hexdigest():
            raise ValueError(name)
        cpu[name] = data["cpu"]
        records[name] = data["games"]
        results[name] = compare(name, records[name], rosters[name])
        print(name, {k:v["powers"] for k,v in results[name]["all"]["after"]["scores"].items()},
              round(process_time()-start, 2), flush=True)
    lag = restart(records["steady"], records["lag"])
    calibration = single.preparation(np.asarray(rosters["steady"]["params"])[:, 0])
    accuracy = timing_errors(earlier.load(ROOT/"steady.json.gz"), rosters["steady"])
    cpu["report"] = process_time()-start
    print(cpu, sum(cpu.values()), flush=True)
    earlier.save(ROOT/"report.json.gz", dict(scores=results, lag=lag, calibration=calibration,
                                              accuracy=accuracy, cpu=cpu))


if __name__=="__main__":
    main()
