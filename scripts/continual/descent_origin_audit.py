"""CL1943. Changed optics and retrospective diagnostics, with no simulator import."""
import gzip
import json
from pathlib import Path
from statistics import mean

from . import descent_origin_lesson as learner
from .descent_origin_lesson import ROOT, digest, initial

PLAN = ROOT/"CHALLENGE.md"
LOCK = "e202eaa5075c839919cf77754d9a634be0035c17365a995d580aa0eed715b074"
RESULT = ROOT/"challenge.json"
MOVEMENT = ROOT/"movement.json.gz"


def older(film, gravity):
    first = next((t for t in film["trace"] if t["started"] and not t["stopped"]
                  and t["effect"]["request"]),None)
    if not first:
        return
    assert first["effect"]["n"] == 0
    now = first["obs"]["now"]
    base = first["effect"]["request"]["time"]-.5
    frames = [initial.wrist_descent.available(f) for f in film["detections"] if f["gate"]["read"]<=now]
    clock = initial.eye.observe(frames,now,gravity)
    return dict(now=now,estimates=initial.eye.arrival(clock,now,base),
                supported=min(clock.side_n,clock.wrist_n)>0)


def panel(name,folder,role,prior,gravity,files):
    rows,holds = [],[]
    for g in range(4):
        path = ROOT.parent/folder/f"part-{g}.json.gz"
        files.append(path)
        films = [f for f in json.loads(gzip.decompress(path.read_bytes())) if f["role"]==role]
        lessons = []
        for j,f in enumerate(films):
            d = older(f,gravity)
            if j==len(films)-1:
                assert f["level"] is None and d is None and not any(t["started"] for t in f["trace"])
                holds.append(f["seed"])
                continue
            assert f["level"] is not None
            r = dict(panel=name,group=g,seed=f["seed"],slot=j,seen=len(lessons),lesson=None)
            if d:
                assert d["supported"]
                forecast = learner.forecast(d["estimates"],prior,lessons)
                lesson = learner.observe(f,d)
                if lesson:
                    lessons.append(lesson)
                actual = f["contacts"][0]["time"]
                r.update(lesson=lesson,lead_ms=1000*(actual-d["now"]),
                         error={k:1000*(v-actual) for k,v in forecast.items()})
            rows.append(r)
    return dict(rows=rows,holds=holds,stats=learner.stats(rows))


def diagnostic(records, timing):
    windows = {}
    for label,lo in (("before",0),("full",1000/30)):
        rows = [r for r in timing if r["panel"] in ("weak","regular","flex")
                and "lead_ms" in r and r["lead_ms"]>lo-1.e-8*(lo!=0)]
        windows[label] = learner.stats(rows)
    results = []
    for r in records:
        if r["start"] is None:
            continue
        item = dict(seed=r["seed"],law=r["law"],start=r["start"],delta=r["prior"]["n"]-r["base"]["n"],
                    first_move=r["prior"]["before_first"],issue_at=r["prior"]["issue_at"])
        for k in ("base","prior"):
            t = (r["start"]+1+r["phases"][k])/30
            hits = r[k]["hits"]
            def error(h):
                return 1000*(t-h[1][3]) if len(h)>1 else None
            item[k] = dict(fixed=error(r["base"]["hits"]),own=error(hits),n=r[k]["n"],
                           speed=[v[0]*1.e3 for v in hits[:3]],rise=[v[1]*1.e3 for v in hits[:3]])
        results.append(item)
    phase = {}
    for k in ("base","prior"):
        for target in ("fixed","own"):
            v = [r[k][target] for r in results if r[k][target] is not None]
            phase[f"{k}_{target}"] = dict(n=len(v),mae=mean(map(abs,v)),bias=mean(v))
    return dict(windows=windows,phase=phase,rows=results)


def run():
    assert digest(PLAN)==LOCK
    files = [PLAN,Path(__file__),initial.GRAVITY,learner.RESULT,MOVEMENT,
             *(Path(m.__file__) for m in (learner,initial,initial.eye,initial.wrist_descent,initial.release_identity))]
    calibration = json.loads(learner.RESULT.read_text())
    gravity = -json.loads(initial.GRAVITY.read_text())["symmetric"][0][3]
    rows = json.loads(gzip.decompress(MOVEMENT.read_bytes()))["rows"]
    for rec in rows:
        if rec["start"] is not None:
            first = next(x for x in calibration["rows"] if x["seed"]==rec["seed"])
            t = rec["base"]["hits"][0][3]-first["lead_ms"]/1000
            assert abs(t-(rec["start"]+1)/30)<1.e-8
    panels = {k:panel(k,p,r,calibration["prior"],gravity,files) for k,p,r in (
        ("slow","cl1421_sparse_camera/vision/local","online"),("independent","cl1036_dual_clock","separate"))}
    return dict(panels=panels,diagnostic=diagnostic(rows,calibration["rows"]),
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=="__main__":
    data = run()
    RESULT.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(data["diagnostic"]["phase"])
    for k,v in {**{k:p["stats"] for k,p in data["panels"].items()},**data["diagnostic"]["windows"]}.items():
        print(k,v["active"],v["lessons"],{m:round(s["mae"],2) for m,s in v["errors"].items()})
