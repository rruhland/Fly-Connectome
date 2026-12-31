"""CL1982. Paired recognition, actual rises, motion costs and public optical comparison."""
import csv
import gzip
from hashlib import sha256
import io
import json
from statistics import median
import subprocess
from time import process_time

import numpy as np

from . import support_arc_challenge as trial, support_arc_radius as radius
from .support_arc_challenge import ROOT, TEST, MODES, sim, field, audit

marks = audit.desk_landmarks
DIGEST = "a7e384daead46b4610fbd3bc2dbfeda9fc7d6a2a8bd225dc283c314d50ecdce8"


def read(name):
    return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))


def key(r):
    return r["index"], r["extra"], r["case"]


def quantiles(values):
    return np.percentile(values, [0., 50., 95., 100.]).tolist() if len(values) else None


def screen(data, low):
    """Visible subsets of CL1965 timing, without imputing absent channels.

    This is a diagnostic on recorded gap and presence only. The filtered
    triples and unknown held reference in the real observer can differ.
    """
    for a, b, c in zip(data, data[1:], data[2:]):
        if (not low-200. <= c["stamp"] < low or c["size"] is None or not c["wrist"]
                or any(r["gap"] is None or r["dx"] is None for r in (a,b,c))):
            continue
        dt = c["stamp"]-b["stamp"]
        if (12. <= dt <= 80. and b["stamp"]-a["stamp"]<=85. and .63 <= c["size"]<1.45
                and .075 < .020*c["gap"] < .37 and abs(.020*c["dx"]) < .055
                and (b["gap"]-c["gap"])*20./dt > .39):
            return low-c["read"]


def attempt(data):
    active = [v for v in data if v["gap"] is not None and v["dx"] is not None]
    position = next((b for a, b, c in zip(active, active[1:], active[2:])
                     if b["read"] >= 0. and b["gap"] < min(a["gap"], c["gap"], 3.8)), None)
    if not position:
        return None
    # Retrospective only. Last three frame periods of approach plus the low.
    observed = [r for r in data if -100. <= r["stamp"]-position["stamp"] <= 1.e-8]
    sizes = [r["size"] for r in observed if r["size"] is not None]
    return dict(stamp=position["stamp"], read=position["read"], gap=position["gap"],
                subset_lead=screen(data, position["stamp"]), sizes=sizes, enlarged=any(v > 1.45 for v in sizes), wrist=sum(r["wrist"] for r in observed),
                periods=np.diff([r["stamp"] for r in observed]).tolist(),
                age=[r["read"]-r["stamp"] for r in observed], frames=len(observed))


def optical_comparison(samples):
    collected = [attempt(x) for x in samples]
    active = [x for x in collected if x]
    values = lambda k: [x for r in active for x in r[k]]
    leads = [x["subset_lead"] for x in active if x["subset_lead"] is not None]
    return dict(subset_screen=len(leads), subset_lead_ms=quantiles(leads), subset_67=sum(t>=67 for t in leads),
                n=len(samples), lows=len(active), enlarged=sum(x["enlarged"] for x in active),
                peak_ratio=quantiles([max(x["sizes"]) for x in active if x["sizes"]]),
                frames=sum(x["frames"] for x in active), wrist=sum(x["wrist"] for x in active),
                measured=len(values("sizes")), period_ms=quantiles(values("periods")),
                delivery_ms=quantiles(values("age")), low_gap=quantiles([x["gap"] for x in active]))


def recorded():
    raw = subprocess.check_output(["git", "show", marks.DESK])
    assert sha256(raw).hexdigest() == DIGEST
    traces = {k: [] for k in range(51, 59)}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        def get(k):
            return float(row[k]) if row[k] else None
        traces[int(row["id"])].append(dict(read=get("read_ms"), stamp=get("frame_ms"),
                                          gap=get("gap_r"), dx=get("dx_r"), wrist=int(row["wrist"]),
                                          size=get("ball_radius_ratio")))
    pairs = [marks.landmarks([marks.Mark(r["stamp"],r["read"],r["gap"],r["dx"])
                              for r in group if r["read"]>=0.]) for group in traces.values()]
    return dict(source=marks.DESK, sha256=DIGEST, stats=optical_comparison(list(traces.values())),
                landmarks=marks.summary(pairs),
                activations={k: attempt(v) for k, v in traces.items()})


def estimated(r):
    radii = [f["ball"][2] for f in r["marks"] if f["now"] <= 0. and f["ball"] and f["face"]]
    if len(radii) < 3:
        return []
    scale = median(radii)
    out = []
    for f in r["marks"]:
        a, b = f["face"], f["ball"]
        out.append(dict(read=f["now"]*1000, stamp=f["stamp"]*1000, wrist=int(bool(f["wrist"])),
                        dx=(b[0]-a[0])/scale if a and b else None,
                        gap=(a[1]-b[1])/scale if a and b else None,
                        size=b[2]/scale if b else None))
    return out


def passive(rows):
    stats = {}
    for mode in MODES:
        ids = [r["first"][mode] for r in rows]
        cues = [(k, r) for k, r in zip(ids, rows) if k is not None]
        leads = [1000*(r["deadline"]-k/30.) for k, r in cues if r["deadline"] is not None]
        unresolved = sum("different" in r and (r["different"] is None or k<r["different"])
                         for k, r in cues)
        stats[mode] = dict(n=len(rows), registered=sum(r["registered"] for r in rows),
                           cues=len(cues), timely=sum(t>0 for t in leads), lead_ms=quantiles(leads),
                           identical_through_cue=unresolved)
    return stats


def panel(entries, modes=TEST):
    series = {}
    for mode in modes:
        data = [row["results"][mode] for row in entries]
        s = field.score(data)
        leads = [1000*(r["hits"][0][3]-r["start"]/30.) for r in data if r["active"] and r["hits"]]
        s.update(contact_lead=quantiles(leads), no_contact=sum(not r["hits"] for r in data),
                 dip=sum(any(r["dip"]) for r in data), late=sum(r["late"] for r in data), timely=sum(r["active"] and not r["late"] for r in data),
                 wait=sum(not r["active"] for r in data), strict_powers=sum(r["strict"] for r in data),
                 distribution=np.bincount([r["power"] for r in data], minlength=9).tolist(),
                 lead67=sum(r["active"] and bool(r["hits"]) and r["hits"][0][3]-r["start"]/30.>=.067
                            for r in data), landmarks=marks.summary([r["landmarks"] for r in data]),
                 active_only=field.audit.summary([r for r in data if r["active"]]) if s["armed"] else None)
        impacts = []
        for contact in range(3):
            here = [r["hits"][contact] for r in data if len(r["hits"])>contact]
            impacts.append(dict(n=len(here), radius_mm=quantiles([1000.*h[2] for h in here]),
                                speed_m_per_s=quantiles([h[0] for h in here]),
                                rise_mm=quantiles([1000.*h[1] for h in here])))
        s["contact"] = impacts
        s["late_pairs"] = [sum(r["late"] and r[k]>=2 for r in data) for k in ("power","strict")]
        s["timely_pairs"] = [sum(not r["late"] and r[k]>=2 for r in data) for k in ("power","strict")]
        s["worst_coast_mm"] = max(r["coast_mm"] for r in data)
        for k in ("coast_axis", "coast_mm", "coast_deg", "issued_axis", "measured_axis", "rest"):
            s[k] = np.mean([r[k] for r in data], axis=0).tolist()
        series[mode] = s
    return series


def contrast(entries, prior, mode):
    a, b = ([r["results"][x] for r in entries] for x in (prior, mode))
    paired = audit.study.pair(a, b)
    early = lambda r: r["active"] and not r["late"]
    paired["timely"] = [sum(early(y) and not early(x) for x, y in zip(u, v)) for u, v in ((a,b), (b,a))]
    shifts = []
    for room in range(trial.N):
        group = [(x, y) for x, y in zip(a, b) if x["index"]==room]
        shifts.append([sum(int(early(y))-int(early(x)) for x, y in group),
                       *[sum(int(y[k]>=2)-int(x[k]>=2) for x, y in group)
                         for k in ("power", "strict")]])
    paired["by_room"] = shifts
    delta = np.array(shifts)
    paired["remove_best"] = (delta.sum(axis=0)-delta.max(axis=0)).tolist()
    return paired


def bounds(views, episodes):
    """First possible distinction from an invisible suspension at rest."""
    holds = {key(r): r for r in views}
    active = {key(r): r for r in episodes}
    result = {}
    for name, matched in trial.ALIGNED.items():
        subset = []
        for (i, h, case), r in holds.items():
            if case != name:
                continue
            clean = holds[(i, h, matched)]
            k = r["different"]
            for field_name in ("traces", "hashes"):
                assert r[field_name][:k] == clean[field_name][:k]
            def prior_marks(record):
                return [m for m in record["marks"] if k is None or round(30.*m["now"])<k]
            assert prior_marks(clean) == prior_marks(r)
            if k is not None:
                assert r["hashes"][k] != clean["hashes"][k]
            subset.append((k, clean["deadline"], active[(i, h, matched)]))
        leads = [1000*(t-k/30.) for k,t,_ in subset if k is not None and t is not None]
        result[name] = dict(n=len(subset), found=len(leads), possible_ms=quantiles(leads),
                            before_contact=sum(v>0 for v in leads), lead67=sum(v>=67 for v in leads))
        for mode in TEST:
            early = [e["results"][mode] for k,t,e in subset if e["results"][mode]["active"]
                     and (k is None or e["results"][mode]["start"]<k)]
            result[name][mode] = dict(before_difference=len(early), pairs=sum(r["power"]>=2 for r in early))
    return result


def variation(views):
    """Coverage across apparent sizes and exposure conditions."""
    held, side, wrist = [], [], []
    for r in views:
        pre = [f["ball"][2] for f in r["marks"] if f["now"]<=0. and f["ball"] and f["face"]]
        if len(pre)>=3:
            held.append(median(pre))
        a, b = sim.pair(trial.SEED, r["index"], reach=r["flags"]["reach"],
                        loss=r["flags"]["loss"])._streams
        side.append(a.cfg.shutter_s)
        wrist.append(b.cfg.shutter_s)
    return dict(n=len(views), held=len(held), radius=quantiles(held),
                side_shutter=quantiles(side), wrist_shutter=quantiles(wrist))


def summarize(views, episodes):
    regular = [r for r in views if r["case"] in sim.POSITIVE]
    holds = [r for r in views if r["case"] in trial.NEGATIVE]
    names = (*sim.POSITIVE, *trial.NEGATIVE)
    assert [key(r) for r in regular] == [key(r) for r in episodes]
    assert len({key(r) for r in views}) == len(views)
    assert all(len([r for r in views if r["case"]==name]) == 2*trial.N for name in names)
    active = dict(all=panel(episodes))
    for i in range(trial.N):
        room = [r for r in episodes if r["index"]==i]
        active[f"room_{i}"] = panel(room)
    for name in sim.POSITIVE:
        active[name] = panel([r for r in episodes if r["case"]==name])
    for label in ("tip", "reach", "loss", "strong"):
        for condition in (True, False):
            active[f"{label}_{condition}"] = panel([r for r in episodes if r["flags"][label]==condition])
    for extra in (0., .04):
        active[f"extra_{extra}"] = panel([r for r in episodes if r["extra"]==extra])
    groups = {name: [r for r in views if r["case"]==name] for name in names}
    groups.update(genuine=regular, holds=holds,
                  visible=[r for r in holds if r["case"] not in trial.ALIGNED],
                  invisible=[r for r in holds if r["case"] in trial.ALIGNED])
    sightings = {k: passive(g) for k, g in groups.items()}
    vs = {mode: {prior: contrast(episodes, prior, mode) for prior in TEST if prior!=mode}
          for mode in ("arc", "checked", "follow")}
    checks = {}
    for mode, pairs in vs.items():
        checks[mode] = dict(
            timely=all(active["all"][mode]["timely"]>active["all"][k]["timely"] for k in ("strict","cross")),
            visible=(sightings["visible"][mode]["cues"]<=sightings["visible"]["cross"]["cues"]
                     and sightings["visible"][mode]["cues"]<sightings["visible"]["strict"]["cues"]),
            pairs=all(active["all"][mode][kind][1]>active["all"][k][kind][1]
                      for k in ("strict","cross") for kind in ("runs","strict")),
            turns=all(active["all"][mode]["measured"][3]<=active["all"][k]["measured"][3]
                      for k in ("strict","cross")))
    return dict(views=sightings, active=active, paired=vs, checks=checks, bounds=bounds(views, episodes),
                variation=variation(regular),
                raw_size=optical_comparison([estimated(r) for r in regular]),
                cpu_ms=quantiles([cost for r in views for cost in r["cpu_ms"]]),
                first_actions={k: sum((r["first"][k] if r["first"][k] is not None else 60)
                                      ==e["results"][k]["start"] for r, e in zip(regular, episodes))
                               for k in TEST})


def stress(stress_views, stress_episodes, views, episodes):
    raw = {key(r): r for r in views}
    baseline = {key(r): r for r in episodes}
    for r in stress_views:
        assert r["hashes"] == raw[key(r)]["hashes"]
        for x,y in zip(r["marks"], raw[key(r)]["marks"], strict=True):
            assert {k:v for k,v in x.items() if k!="ball"} == {k:v for k,v in y.items() if k!="ball"}
            if x["ball"]:
                assert x["ball"][:2] == y["ball"][:2] and x["ball"][2]>=y["ball"][2]
            else:
                assert y["ball"] is None
    selected = [v for v in stress_views if v["case"] in sim.POSITIVE]
    assert [key(r) for r in selected] == [key(r) for r in stress_episodes]
    assert len(selected)==2*trial.N and len(stress_views)==len(selected)*(1+len(radius.HOLD))
    assert len({key(v) for v in stress_views})==len(stress_views)
    before = [baseline[key(r)] for r in stress_episodes]
    controls = [r for r in stress_views if r["case"] in radius.HOLD]
    visible = [r for r in controls if r["case"] not in trial.ALIGNED]
    hidden = [r for r in controls if r["case"] in trial.ALIGNED]
    paired = {mode: audit.study.pair([r["results"][mode] for r in before],
                                      [r["results"][mode] for r in stress_episodes])
              for mode in TEST}
    from .support_arc_retreat_score import first as withdrawal
    by_case = {}
    for name in radius.HOLD:
        altered = [r for r in controls if r["case"]==name]
        before_marks = [raw[key(r)] for r in altered]
        by_case[name] = dict(raw=passive(before_marks), stress=passive(altered),
                             later=sum(withdrawal(r) is not None for r in altered))
    return dict(passive=dict(visible=passive(visible), invisible=passive(hidden), genuine=passive(selected)),
                by_case=by_case,
                raw_size=optical_comparison([estimated(raw[key(r)]) for r in selected]),
                stress_size=optical_comparison([estimated(r) for r in selected]), paired=paired,
                raw=panel(before), active=panel(stress_episodes),
                contrasts={k: contrast(stress_episodes, k, "arc") for k in ("strict", "cross")})


def buffer_summary(content):
    readings = [s for r in content["rows"] for s in r["records"]]
    return dict(cases=len(content["rows"]), n=len(readings),
                mismatch=sum(s["matched"]!=s["standard"] for s in readings),
                observed={name: sum(s["matched"][name] for s in readings)
                          for name in ("paired","arc","cross","follow")},
                side=sum(s["side"] for s in readings), wrist=sum(s["wrist"] for s in readings),
                cpu_ms=quantiles([s["cpu_ms"] for s in readings]))


def tilt_pair(episodes, alternatives):
    lookup = {key(r): r for r in episodes}
    paired = []
    shifts = []
    assert len(alternatives)==2*trial.N==len({key(a) for a in alternatives})
    for changed in alternatives:
        base = lookup[key(changed)]
        assert base["flags"]["tip"]!=changed["positive"]
        a, b = base["results"]["arc"], changed["result"]
        if not changed["positive"]:
            a,b = b,a
        paired.append(dict(results=dict(nominal=a, positive=b)))
        if a["landmarks"] and b["landmarks"]:
            shifts.append(b["landmarks"]["drift_r"]-a["landmarks"]["drift_r"])
    panels = panel(paired, ("nominal", "positive"))
    equal = [p for p in paired if len({x["start"] for x in p["results"].values()})==1
             and p["results"]["nominal"]["active"]]
    return dict(groups=panels, paired=contrast(paired, "nominal", "positive"),
                common_starts=panel(equal, ("nominal", "positive")) if equal else None,
                common_lows=len(shifts), positive_shift=sum(s>0 for s in shifts),
                delta=quantiles(shifts))


def retained(original, complete):
    baseline = {(r["index"], r["hold"]): r for r in original["rows"]}
    rows = complete["rows"]
    assert len(rows)==12 and len({(r["index"], r["hold"]) for r in rows})==12
    before = [baseline[(r["index"], r["hold"])] for r in rows]
    result = {}
    for k in MODES:
        def timely(r):
            t = r["first"][k]
            return t is not None and r["deadline"] is not None and .6<t<r["deadline"]
        result[k] = dict(before=sum(map(timely,before)), after=sum(map(timely,rows)),
                         gain=sum(timely(b) and not timely(a) for a,b in zip(before,rows)),
                         loss=sum(timely(a) and not timely(b) for a,b in zip(before,rows)))
    return result


def report():
    t0 = process_time()
    cpu = {k: read(k)["cpu"] for k in ("pilot", "contrast")}
    rows = {}
    for mode in ("passive", "responsive"):
        rows[mode] = []
        for k in range(0, trial.N, 3):
            name = f"{mode}-{k:02d}-{k+3:02d}"
            d = read(name)
            cpu[name] = d["cpu"]
            rows[mode].extend(d["rows"])
    result = summarize(rows["passive"], rows["responsive"])
    extra, responses = [], []
    for k in range(0, trial.N, 3):
        name = f"radius-{k:02d}-{k+3:02d}"
        d = read(name)
        cpu[name] = d["cpu"]
        extra.extend(d["views"])
        responses.extend(d["episodes"])
    buf = read("buffer")
    cpu["buffer"] = buf["cpu"]
    earlier = read("history")
    entry = read("entry")
    complete = read("retention")
    from .support_arc_retreat_score import summary as retreat
    withdrawal = read("retreat")
    cpu["retreat"] = withdrawal["cpu"]
    result["retreat"] = retreat(rows["passive"], rows["responsive"], withdrawal)
    tilt = read("tilt")
    cpu["tilt"] = tilt["cpu"]
    result["tilt"] = tilt_pair(rows["responsive"], tilt["rows"])
    cpu["retention"] = complete["cpu"]
    cpu["history"] = earlier["cpu"]
    cpu["entry"] = entry["cpu"]
    result.update(history=dict(panel=earlier["summary"],
                               fingertip={r["case"]: r["first"] for r in earlier["cases"]}),
                  entry=dict(all=entry["all"], by_hold=entry["by_hold"], retained=retained(entry, complete)))
    result.update(real=recorded(), buffer=buffer_summary(buf),
                  radius=stress(extra, responses, rows["passive"], rows["responsive"]))
    cpu["report"] = process_time()-t0
    result.update(cost=cpu, seconds=sum(cpu.values()))
    return result


def main():
    result = report()
    with (ROOT/"summary.json").open("x") as out:
        json.dump(result, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    print(result["checks"], result["seconds"])


if __name__ == "__main__":
    main()
