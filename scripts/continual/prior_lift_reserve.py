"""CL1893. Assess speed substitutions and a prior optical lesson after CL1892."""
from pathlib import Path
import numpy as np

from . import speed_shortfall_score as study, arc_balance as optics
from .speed_shortfall_score import grade, pair, exp, live, actor, films, bench, sessions

ROOT = Path("artifacts/cl1893_prior_lift_reserve")
RESULT = ROOT/"results.json.gz"
LIMITS = np.arange(5)*.025
ROLES = ("reset","carry","observed","fast","slow")


def lesson(detections,readings):
    evidence = actor.reader.observe(detections)
    if not evidence or not 0<evidence["ratio"]<float("inf"):
        return None
    hits = optics.observe(detections,readings)["regular"]["segments"]
    best = hits[1] if len(hits)>1 else None
    return dict(ratio=evidence["ratio"],speed=best["combined"] if best and best["eligible"] else None)


def choices(prior):
    speed = prior["speed"] if prior else None
    return dict(reset=False,carry=True,observed=speed is not None,
                fast=speed is not None and speed>=.120,slow=speed is not None and speed<.120)


def grade_speed(row):
    v = np.array([t[0] for t in row["hits"][1:row["rises"]+1]])
    assert len(v)==row["rises"]
    active = v[:,None]>LIMITS
    prefix = active.cumprod(0).sum(0)
    assert prefix[2]==row["n"]
    return dict(prefix=prefix,all=active.sum(0))


def paths():
    for d in pair.read(bench.BANK)["records"]:
        yield Path(d["file"])
    for i in range(24):
        yield live.study.path(i,"base" if live.study.use(i,"base") else "online")
    for h in study.coverage.ROLES:
        for i in range(24):
            yield exp.path(i,h)


def collect(rows,files):
    items = []
    for d,f in zip(rows,paths(),strict=True):
        files.append(f)
        r, = pair.read(f)
        assert r["seed"]==d["seed"]
        if d["i"]%(6 if d["panel"]=="original" else 4)==0:
            previous = []
        j,ratio = d["before"]["carry"]
        prior = previous[j] if j is not None else None
        if prior:
            assert prior["ratio"]==ratio and prior["i"]<d["i"]
        choice = choices(prior)
        reading = [(t["obs"]["now"]*1000.,t["encoder"],t["stopped"]) for t in r["trace"]]
        value = lesson(r["detections"],reading)
        if value:
            previous.append(dict(value,i=d["i"]))
        items.append(dict(seed=d["seed"],panel=d["panel"],prior=prior,lesson=value,choice=choice,
                          **{k:grade_speed(d[k]) for k in ROLES[:2]}))
    return items


def summary(rows,items,role):
    picked = []
    for d,r in zip(rows,items,strict=True):
        k = "carry" if r["choice"][role] else "reset"
        picked.append(dict(d,base=d["reset"],chosen=d[k],rates=r[k]))
    return dict(grade.stats(picked,"chosen"),
                **{k:np.sum([p["rates"][k] for p in picked],0) for k in ("all","prefix")})


def main():
    files = [ROOT/"PROTOCOL.md",study.RESULT,bench.BANK,
             *(Path(m.__file__) for m in (study,actor.reader,grade,optics,optics.arc)),Path(__file__)]
    rows = pair.read(study.RESULT)["rows"]
    items = collect(rows,files)
    panels = {"held":slice(48,168),"practice":slice(48),"other":slice(48,120),"lively":slice(120,144),
              **{k:slice(i,i+24) for k,i in zip(("low","mid","high"),(144,168,192),strict=True)}}
    stats = {g:{k:summary(rows[b],items[b],k) for k in ROLES} for g,b in panels.items()}
    sessions.base.write(RESULT,dict(rows=items,stats=stats,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
