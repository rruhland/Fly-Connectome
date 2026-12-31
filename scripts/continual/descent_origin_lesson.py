"""CL1943. Public offsets learned from observed rebounds of completed films."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from . import descent_origin_score as initial, arc_credit as arc, shaft_clock, depth_practice
from .descent_origin_score import ROOT, digest

PLAN = ROOT/"LESSON.md"
LOCK = "cf6d7443ef394353a35d70db4342f7aac96ff8f59f6e6c40c4eaea5218c3e7f0"
RESULT = ROOT/"lesson.json"
CUES = ("side", "wrist", "both", "nominal")


def learn(detections, encoder, estimates):
    """Accept only already delivered views and encoders through the stopping read."""
    eye = shaft_clock.align(shaft_clock.centerline(detections,encoder))
    frames = arc.sight(detections)
    cuts = arc.lows(frames)
    if not cuts or not eye["fitted"]:
        return None
    hit = arc.arc(frames,cuts[0],float("-inf"),cuts[1] if len(cuts)>1 else float("inf"))
    if not hit:
        return None
    offsets = {}
    for key in CUES:
        lag = eye["age"] if key!="nominal" else .04
        before = estimates[key if key!="nominal" else "wrist"]
        offsets[key] = float(max(-.060,min(.060,hit["time"]/1000-lag-before)))
    return offsets


def forecast(estimates, prior, lessons):
    wrist = estimates["wrist"]
    def update(key):
        return mean([prior[key]]+[v[key] for v in lessons])
    revised = wrist+update("wrist")
    return dict(base=estimates["base"], prior=wrist+prior["wrist"], updated=revised,
                side=estimates["side"]+update("side"), both=estimates["both"]+update("both"),
                first=wrist+(lessons[0] if lessons else prior)["wrist"],
                latest=wrist+(lessons[-1] if lessons else prior)["wrist"],
                cold=wrist+mean(v["wrist"] for v in lessons) if lessons else estimates["base"],
                nominal=wrist+update("nominal"), reverse=wrist-update("wrist"),
                late=revised+.016,early=revised-.016)


def observe(film, decision):
    if not decision:
        return None
    trace = film["trace"]
    stop = next((j+1 for j,t in enumerate(trace) if t["stopped"]),len(trace))
    encoder = [(t["obs"]["now"],t["encoder"]) for t in trace[:stop]]
    detections = [r for r in film["detections"] if r["gate"]["read"]<=encoder[-1][0]]
    return learn(detections,encoder,decision["estimates"])


def stats(rows):
    active = [r for r in rows if "error" in r]
    groups = sorted({r["group"] for r in active})
    def metrics(k):
        errors = [abs(r["error"][k]) for r in active]
        def gain(r):
            return abs(r["error"]["base"])-abs(r["error"][k])
        return dict(mae=mean(errors),bias=mean(r["error"][k] for r in active),worst=max(errors),
                    better=sum(gain(r)>1.e-6 for r in active),worse=sum(gain(r)<-1.e-6 for r in active),
                    omit=min(mean(gain(r) for r in active if r["group"]!=g) for g in groups))
    return dict(n=len(rows),active=len(active),lessons=sum(bool(r["lesson"]) for r in rows),
                prior_only=sum(not r["seen"] for r in active),
                errors={k:metrics(k) for k in active[0]["error"]})


def run():
    assert digest(PLAN)==LOCK and digest(initial.PLAN)==initial.LOCK
    files = [PLAN,initial.PLAN,initial.GRAVITY,initial.TIMING,Path(__file__),
             *(Path(m.__file__) for m in (initial,initial.eye,initial.release_identity,initial.wrist_descent,
                                           arc,shaft_clock,depth_practice))]
    gravity = -json.loads(initial.GRAVITY.read_text())["symmetric"][0][3]
    data = json.loads(initial.TIMING.read_text())
    def source(folder, i):
        path = ROOT.parent/folder/f"{'active' if i<24 else 'select'}-{i}.json.gz"
        files.append(path)
        film, = json.loads(gzip.decompress(path.read_bytes()))
        return film
    samples = []
    for i in range(24):
        film = source("cl1902_repeat_damping/constant",i)
        sample = observe(film,initial.estimate(film,gravity))
        samples.append(sample)
    prior = {k:mean(x[k] for x in samples if x) for k in CUES}
    short = "cl1884_short_flight/online"
    holds = []
    rows = []
    lessons = defaultdict(list)
    test = [(r["panel"],r["i"],initial.PANELS[r["panel"]]) for r in data["rows"]]
    test.extend(("short",i,short) for i in range(28))
    for panel,i,folder in test:
        film = source(folder,i)
        decision = initial.estimate(film,gravity)
        if i>=24:
            assert decision is None and not any(t["started"] for t in film["trace"])
            holds.append(film["seed"])
            continue
        g,j = divmod(i,dict(short=4,delay=5).get(panel,6))
        group = f"{panel}-{g}"
        history = lessons[group]
        row = dict(panel=panel,i=i,seed=film["seed"],slot=j,group=group,seen=len(history),lesson=None)
        if decision:
            estimates = forecast(decision["estimates"],prior,history)
            lesson = observe(film,decision)
            if lesson:
                history.append(lesson)
            actual = film["contacts"][0]["time"]
            row.update(lesson=lesson,error={k:1000*(v-actual) for k,v in estimates.items()},
                       lead_ms=1000*(actual-decision["now"]))
        rows.append(row)
    sets = {k:[r for r in rows if r["panel"]==k] for k in (*initial.PANELS,"short")}
    sets["main"] = [r for r in rows if r["panel"] in ("weak","regular","flex")]
    for k in ("main","delay","short"):
        for label,first in (("first",True),("later",False)):
            sets[k+"_"+label] = [r for r in sets[k] if (r["slot"]==0)==first]
    sets["shifted"] = [r for r in sets["delay"] if r["slot"] in (2,3)]
    return dict(practice=samples,prior=prior,rows=rows,holds=holds,report={k:stats(v) for k,v in sets.items()},
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=="__main__":
    data = run()
    RESULT.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(data["prior"])
    for k,s in data["report"].items():
        print(k,s["active"],s["lessons"],{m:round(v["mae"],2) for m,v in s["errors"].items()})
