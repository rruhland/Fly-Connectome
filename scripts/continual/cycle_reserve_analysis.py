"""CL1818. Compare observed command changes, paired drift and movement. No simulator."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import time

import numpy as np

from . import motion_quality, bounce_discovery_turns as rapid, cycle_reserve_motor as motor

ROOT = Path("artifacts/cl1818_cycle_reserve")
STEP = 360/4096


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def first_write(a, b):
    for j, (u, v) in enumerate(zip(a["issued"], b["issued"], strict=True)):
        if u != v:
            return j
    return None


def paired_lift(a, b):
    """First common powered contact strictly AFTER the first changed write."""
    index = first_write(a, b)
    if index is None:
        return dict(changed=False)
    now = (index+1)/30
    later = [j for j in range(1, min(a["hits"], b["hits"])+1)
             if min(a["contacts"][j][3], b["contacts"][j][3]) > now+1.e-10]
    if not later:
        return dict(changed=True, at=index)
    j = later[0]
    pair = (a, b)
    def mm(k):
        return [1000*s["contacts"][j][k] for s in pair]
    out = dict(changed=True, at=index, lift=j, speed=mm(0), height=mm(1), radius=mm(2),
               vy=[1000*s["lateral"][j][1] for s in pair],
               lead=[1000*(s["contacts"][j][3]-now) for s in pair])
    if all(len(s["lateral"]) > j+1 for s in pair):
        out["next_radius"] = [1000*s["radius"][j+1] for s in pair]
    return out


def first_loss(a, b):
    """Classify the first missing power, retaining the alternate contact as reference."""
    if a["hits"] >= b["hits"]:
        return None
    k = a["hits"]+1
    miss = a["contacts"][k]
    if miss[3] <= 0:
        cause = "rim" if miss[2] > .076 else "unobserved"
    elif miss[3] >= a.get("deadline", float("inf")):
        cause = "expiry"
    elif miss[1] < .045:
        cause = "height" if miss[0] > .05 else "speed_and_height"
    elif miss[0] <= .05:
        cause = "speed"
    else:
        cause = "expiry"
    return dict(index=k, cause=cause, observed=miss, other=b["contacts"][k])


def contrast(rows, candidate, baseline):
    pairs = [(r["slots"][candidate], r["slots"][baseline]) for r in rows]
    a, b = np.array([[x["hits"], y["hits"]] for x, y in pairs]).T
    d = a-b
    paired = [dict(seed=r["seed"], offer=r["offer"], loss=first_loss(*p), **paired_lift(*p))
              for r, p in zip(rows, pairs, strict=True)]
    stats = {}
    for key in ("lead", "speed", "height", "radius", "vy", "next_radius"):
        values = [v[key] for v in paired if key in v]
        if values:
            z = np.abs(np.array(values))
            stats[key] = dict(n=len(values), mean=z.mean(0), median=np.median(z, axis=0),
                              smaller=int((z[:, 0] < z[:, 1]-1.e-6).sum()),
                              larger=int((z[:, 0] > z[:, 1]+1.e-6).sum()))
    return dict(net=d.sum(), gained=d.clip(min=0).sum(), lost=(-d).clip(min=0).sum(),
                after_omission=d.sum()-d.max(initial=0),
                changed=sum(s["changed"] for s in paired),
                changed_power=int(np.count_nonzero(d)), changed_drops=[r["seed"] for r in paired if r["changed"]],
                reaches=[dict(k=k, gain=int(((a>=k)&(b<k)).sum()), loss=int(((a<k)&(b>=k)).sum()))
                         for k in (1, 2, 3, 4, 5, 6, 8)], first_lift=stats, paired=paired)


def movement(s, row, stop):
    """Include the stopped read, exactly as in the CL1812 audit."""
    start = s["onset"]
    if start is None:
        return None
    t = slice(start-1, min(stop+1, len(s["issued"])))
    u = np.array(s["issued"])[t]*STEP
    q = np.array([r["measured"] for r in row["trace"][16:]])[t]
    np.testing.assert_allclose(q[:, 1:4], np.array(s["measured"])[t], atol=1.e-8)
    data = dict(length=len(q)-1)
    for name, x in (("issued", u), ("measured", q)):
        metrics = motion_quality.score(np.arange(len(x))/30., x, motion_quality.AXES)["arm"]
        data[name] = dict(**metrics, pitch=len(list(rapid.events(x[:, 1:4]))))
    return data


def motion_means(values):
    out = {}
    active = [s for s in values if s is not None]
    for key in ("issued", "measured"):
        valid = [s for s in active if s[key]["jerk_per_speed"] is not None]
        out[key] = dict(pitch=sum(s[key]["pitch"] for s in active),
                        turns=sum(s[key]["reversals"] for s in active),
                        **{f: np.average([s[key][f] for s in valid], weights=[s["length"] for s in valid])
                           for f in ("speed", "jerk_per_speed")})
    return out


def summarize(rows):
    out = {}
    for role in rows[0]["slots"]:
        trials = [r["slots"][role] for r in rows]
        totals = {key:sum(t[key] for t in trials) for key in ("hits", "floor", "rises", "high", "strong")}
        hits = np.array([s["hits"] for s in trials])
        active = [s["motion"] for s in trials if s["motion"]]
        totals.update(depth=[int((hits>=k).sum()) for k in (1, 2, 3, 4, 5, 6, 8)],
                      median=np.median(hits), best=hits.max(),
                      full={key:sum(s[key]["pitch"] for s in active) for key in ("issued", "measured")},
                      peak_tail=max((s["tail"] for s in active), default=None),
                      complete_tail=sum(s["tail_frames"] == 15 for s in active))
        out[role] = totals
    return out


def authority(rows):
    """Count saturation on identical windows in each switched trial."""
    result = {}
    for role in rows[0]["slots"]:
        if role == "frozen":
            continue
        counts = np.zeros(4, int)
        for r in rows:
            if r["switch"] is None:
                continue
            s = r["slots"][role]
            start = s.get("onset", r.get("onset")) + r["switch"]
            stop = min(z.get("stop", r.get("stop")) for z in r["slots"].values())
            pitch = np.array(s["issued"])[start-2:stop, 1:4]
            delta = np.diff(pitch, axis=0)
            acc = abs(np.diff(delta, axis=0)) >= 4
            speed = abs(delta[1:]) >= 8
            counts += [acc.size, acc.sum(), speed.sum(), (acc | speed).sum()]
        result[role] = dict(zip(("writes", "acceleration", "speed", "either"), counts, strict=True))
    return result


def attribution(rows):
    """The grade is used only to separate reversals preceding and following a miss."""
    out = {}
    for role in ("ordinary", "average", "active", "governed"):
        totals = {}
        first = []
        for channel in ("issued", "measured"):
            counts = np.zeros((2, 3), int)
            for r in rows:
                s = r["slots"][role]
                start = s.get("onset", r.get("onset"))
                if start is None:
                    continue
                stop = s.get("stop", r.get("stop"))
                switch = r["switch"]
                q = np.array(s[channel])
                if channel == "issued":
                    q = q[:, 1:4]*STEP
                turns = list(rapid.events(q[start-1:stop+1]))
                assert len(turns) == s["motion"][channel]["pitch"]
                for j, axis in turns:
                    k = j+start-1
                    band = int(switch is not None and k >= start+switch)
                    counts[band, rapid.bucket(s, k)] += 1
                if channel == "issued" and role == "governed":
                    at = first_write(s, r["slots"]["average"])
                    if at is not None:
                        first.append(rapid.bucket(r["slots"]["average"], at))
            totals[channel] = counts
        if first:
            totals["first_change_vs_average"] = np.bincount(first, minlength=3)
        out[role] = totals
    return out


def replay_rate(raw, u, v, origin, age):
    """One post-switch pitch command from the identical measured prefix."""
    delta = np.clip(np.floor(raw+.32*v-.10*(u-origin)+.5), np.maximum(-8,v-4), np.minimum(8,v+4))
    def capacity(x):
        return np.minimum(8, np.minimum(x, (x+4)//2))
    bounded = np.clip(delta, -capacity(34+np.minimum(u-origin, u)), capacity(34-np.maximum(u-origin, u)))
    if age > .120-1/30:
        bounded = np.clip(bounded, -4, 4)
    return u+bounded


def raw_signal(row, slot, weight):
    """Compare the delivered CL956 view with the archived pre-adapter side slope."""
    if slot["switch"] is None:
        return None
    t = row["trace"][16+slot["onset"]:16+slot["stop"]]
    switch = slot["switch"]
    clock, unadjusted = motor.track(t, switch)
    np.testing.assert_allclose(clock, slot["clock"], rtol=0., atol=1.e-9)
    delivered = np.asarray(slot["steering"])
    diff = abs(delivered-unadjusted)
    origin = np.array(row["prefix"]["origin"][1:4])/STEP
    commands = np.array(slot["issued"])[:, 1:4]
    first = None
    for j, r in enumerate(t[switch:]):
        k = slot["onset"]+switch+j
        u = commands[k-1]
        v = u-commands[k-2]
        raw = np.asarray(r["discovery"]["raw"])
        age = r["visionBound"]["age"]
        assert r["rateReadout"]["limit"] == 4
        np.testing.assert_array_equal(replay_rate(raw, u, v, origin, age), commands[k])
        alternate = replay_rate(raw+weight*(unadjusted[j]-delivered[j]), u, v, origin, age)
        if first is None and np.any(alternate != commands[k]):
            first = dict(i=r["i"], actual=commands[k], alternate=alternate)
    return dict(seed=row["seed"], n=len(diff), count=int((diff>1.e-8).sum()), max=diff.max(), first=first,
                coefficient=[s["steering"]["coefficient"] for s in t[switch:]],
                adapted=delivered, unadjusted=unadjusted)


def after_failure(rows):
    """Count uncredited successful lifts after the first failed physical contact."""
    summary = {}
    for name in rows[0]["slots"]:
        records = []
        for r in rows:
            s = r["slots"][name]
            valid = [h for h in s["contacts"][1:] if 0 < h[3] < s.get("deadline", r.get("deadline"))]
            ok = [int(h[1]>=.045 and h[0]>.05) for h in valid]
            first = ok.index(0) if 0 in ok else len(ok)
            assert first == s["hits"]
            run = best = 0
            for success in ok[first+1:]:
                run = (run+1)*success
                best = max(best, run)
            if best:
                records.append(dict(seed=r["seed"], offer=r["offer"], streak=best,
                                    powers=sum(ok[first+1:]), sequence=ok))
        summary[name] = dict(offers=len(records), powers=sum(r["powers"] for r in records),
                             longest=max((r["streak"] for r in records), default=0), records=records)
    return summary


def diagnostics(rows):
    trials = {name:contrast(rows, "active", name) for name in rows[0]["slots"] if name != "active"}
    governor = {name:contrast(rows, "governed", name) for name in ("average", "ordinary")}
    return dict(active=trials, governed=governor, authority=authority(rows), totals=summarize(rows),
                attribution=attribution(rows), after_failure=after_failure(rows))


def main():
    files = [ROOT/f"{name}.json.gz" for name in ("screen", "play", "governed")]
    films, play, governor = map(load, files)
    files += [Path(__file__), Path(motion_quality.__file__), Path(rapid.__file__), Path(motor.__file__), Path(motor.rate.__file__)]
    rows = [r for r in play["rows"] if r["level"]]
    files.append(ROOT/"fit.json")
    weight = json.loads((ROOT/"fit.json").read_bytes())["weights"][-1]
    adapter = []
    windows = {name:[] for name in (*rows[0]["slots"], "governed")}
    for i, (r, g) in enumerate(zip(rows, governor["rows"], strict=True)):
        assert r["seed"] == g["seed"]
        slots = r["slots"]
        slots["governed"] = g["slot"] if g["changed"] else slots["average"]
        assert first_write(slots["governed"], slots["average"]) == g["first"]
        stop = min(s["stop"] for s in slots.values())
        for name, slot in slots.items():
            mode = "prior" if name == "ordinary" else name
            if mode == "governed" and not g["changed"]:
                mode = "average"
            f = ROOT/f"{mode}-{i}.json.gz"
            files.append(f)
            raw, = load(f)
            if name == "active" and (result := raw_signal(raw, slot, weight)) is not None:
                adapter.append(result)
            windows[name].append(movement(slot, raw, stop))
    out = dict(adapter=adapter, screen=diagnostics(films["rows"]), play=diagnostics(rows),
               early=summarize(rows[:8]), later=summarize(rows[8:]),
               matched={k:motion_means(v) for k, v in windows.items()},
               roster=[dict(seed=r["seed"], level=r["level"], switch=r["switch"],
                            scores={k:s["hits"] for k, s in r["slots"].items()}) for r in rows])
    out["pins"] = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest()
                   for f in sorted(set(files))}
    out["cpu"] = time.process_time()
    with (ROOT/"diagnostics.json").open("x") as f:
        json.dump(out, f, allow_nan=False, default=lambda v:v.tolist())
        f.write("\n")


if __name__ == "__main__":
    main()
