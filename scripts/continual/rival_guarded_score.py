"""Reissue public controls and reconstruct the native and pre-intersection scores."""
from collections import Counter
from pathlib import Path
import json
import sys

from . import rival_pressure_score as prior, rival_guarded as study, rival_guarded_witness as proof_run
from .rival_pressure_score import scoring, score, shadow, proof, cpu, job, pins


def fileset(app):
    from . import intercept_games as native
    return {Path(__file__), *[Path(m.__file__) for m in (app,proof_run,prior,scoring,score,score.stats,
        score.stats.audit,score.stats.audit.audit,score.stats.audit.timing,score.calibrate,
        proof,proof.witness,proof.witness.check,score.audit,native,shadow)]}


def comparison(games, source, prefix, files):
    paths = [source/f"{prefix}-{i}.json.gz" for i in range(24)]
    files.update(paths)
    other = [job.read(p)["game"] for p in paths]
    paired = score.compare(games,other)
    paired["later_changes"] = paired.pop("optical")
    # A difference late in the motion may still change the subsequent arrival.
    # Never credit a consequence on separate observations as a paired local save.
    for r in paired["rows"]:
        c = r["change"]
        if not c:
            continue
        g = games[r["i"]]
        t = sum(len(p["obs"]) for p in g["points"][:c["point"]])+c["t"]
        earlier = [(a["tick"],a) for a in g["requests"] if a["tick"]<=t]
        c["since_last_cue"] = None if not earlier else t-earlier[-1][0]
        if not c["early"]:
            c["branch"] = next((m["branch"] for m in g["trials"]
                                    if m.get("cue")==earlier[-1][0]),"ordinary") if earlier else None
    return paired


def relative(a,b):
    """Ratios of full-match summaries. These can change with the stroke mix."""
    result = {}
    for key in ("issued","measured"):
        x,y = a[key],b[key]
        result[key] = {k:x[k]/y[k] if y[k] else None for k in ("rms","jerk","absolute","rapid_rate")}
    return result


def run_panel(panel,app=study):
    from . import intercept_games as native
    t = cpu()
    files = fileset(app)
    with app.court(panel) as (deck,practice,models,locked), native.context():
        files.update(map(Path,locked))
        games,cost = scoring.collect(panel,deck,practice,models,locked,files)
        with job.guard.supported():
            row = scoring.summary(games)
    use = Counter()
    for g in games:
        for b in g["trials"]:
            if "medial" in b:
                use[b["medial"]] += 1
            if "fourth" in b:
                use["revised" if b["fourth"] else "kept"] += 1
            if b.get("pressure",0.):
                use["pressure"] += 1
    files.add(prior.OUT)
    baseline = json.loads(prior.OUT.read_bytes())["panels"][panel]
    old = baseline["data"]
    clear,_ = shadow.checked(app.ROOT/f"clearance-{panel}.json",24,files)
    assert clear["native"]["scores"]==row["scores"]
    earlier = prior.ROOT.parent/("cl1987_rival_settle" if panel=="earlier" else "cl1993_rival_confirm")
    paired = {"settle":comparison(games,earlier,"settle",files),
              "pressure":comparison(games,prior.ROOT,panel,files)}
    if app.ROOT!=study.ROOT:
        paired["guarded"] = comparison(games,study.ROOT,panel,files)
    ratios = relative(row["motion"],old["motion"])
    record = dict(data=row,cost=cost,uses=use,pressure=old["scores"],
              pressure_clear=baseline["clearance"]["before_first"],motion_ratios=ratios,
              paired=paired,clearance=clear,cpu=cpu()-t,pins=pins(files))
    print(panel, row["scores"], row["median"], row["above_two"], row["zeros"], clear["games_affected"],
          use, row["motion"]["measured"], ratios, flush=True)
    for name,d in paired.items():
        print(name,{k:v for k,v in d.items() if k!="rows"})
    with (app.ROOT/f"audit-{panel}.json").open("x") as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write("\n")


def assess(r):
    d,rates = r["data"],r["motion_ratios"]["measured"]
    return dict(complete=d["complete"]==24, immediate=d["zeros"]<=1, median=d["median"]>=5,
        clearance=not r["clearance"]["games_affected"], total=d["total"]>=r["pressure_clear"]["total"],
        # Report the continuous ratios as well. Five percent is descriptive.
        speed=abs(rates["rms"]-1.)<=.05, measured=max(rates["rapid_rate"],rates["jerk"])<=1.05)


def finish(app=study,check=assess):
    files = fileset(app)
    results = {}
    for panel in study.pressure.PANELS:
        source = app.ROOT/f"audit-{panel}.json"
        r = json.loads(source.read_bytes())
        p = r.pop("pins")
        assert pins(map(Path,p))==p
        files.update({source,*map(Path,p)})
        tests = check(r)
        results[panel] = dict(**r,checks=tests,passes=all(tests.values()))
    usage = sum(r["cost"]["replay"]+r["cost"]["play"]+r["cpu"] for r in results.values())
    with (app.ROOT/"summary.json").open("x") as f:
        json.dump(dict(panels=results,advance=all(v["passes"] for v in results.values()),
                       cpu=usage,pins=pins(files)),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    if sys.argv[1]=="summary":
        finish()
    else:
        run_panel(sys.argv[1])
