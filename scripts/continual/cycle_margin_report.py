"""CL2027. Aggregate all finite mechanical checks, including negative results."""
import json
import numpy as np
from .cycle_margin_replay import load, model
from .cycle_margin_flight import demand, BALLS


def capacity(rows):
    point = np.array([[r["point_hi"] for r in g["results"]] for g in rows])
    window = np.array([[r["window_hi"] for r in g["results"]] for g in rows])
    v = 9.81*np.asarray(model.PERIODS)/60.
    result = {}
    for key,cap in (("point",point),("window",window)):
        result[key] = dict(speed_by_period=cap.max(axis=0),e_floor=(v-cap.max(axis=0))/(v+cap.max(axis=0)))
        for law in BALLS:
            ratio = cap/[demand(n,law)["need"] for n in model.PERIODS]
            result[key][law] = dict(allow=int((ratio.max(axis=1)>=1.).sum()),best=ratio.max(),
                                    by_period=ratio.max(axis=0),by_body=ratio.max(axis=1))
    result["max_interpolation_error"] = max(r["error"] for g in rows for r in g["results"])
    return result


def replay(rows):
    data = []
    for g in rows:
        def ratio(row):
            return row["upper"]/demand(row["period"],"combined")["need"]
        r = max(g["results"],key=ratio)
        n = r["period"]
        need = demand(n,"combined")["need"]
        w = r["window"]
        actual = w["native"]
        data.append(dict(tool=g["tool"],body=g["body"],n=n,cap=ratio(r),supply=w["floor"]/need,
                         native=[x["jitter"]/need for x in actual],tilt=max(x["tilt"] for x in actual),
                         measured=[x["measured"] for x in actual],issued=actual[0]["issued"],
                         held_mm=max(x["path_mm"] for x in actual)))
    return data


def flights(rows):
    result = {}
    for law in BALLS:
        cases = [r["cases"][law] for r in rows if r["cases"][law]]
        selected = [c["selected"] for c in cases]
        result[law] = dict(total=len(rows),closes=len(cases),stable=sum(s["rho"]<1. for s in selected),
                           gap=sum(s["clearance"]>=.045 for s in selected))
        for key in ("rise","both","strict"):
            result[law][key] = dict(**{f"all_offsets_{n}":sum(all(x[key]>=n for x in c["trials"]) for c in cases)
                                       for n in (3,9)})
    return result


def scores(trials):
    out = dict(trials=len(trials),edges=sum(t["outcome"]=="edge" for t in trials))
    for key in ("rise","both","strict"):
        v = np.array([t[key] for t in trials])
        f = np.array([t["first_"+key] for t in trials])
        out[key] = dict(first=int(f.sum()),best=int(v.max()),through=[int((v>=n).sum()) for n in (1,2,3,4,8)],
                        first_and_two=int((f & (v>=2)).sum()),first_and_eight=int((f & (v>=8)).sum()),
                        total=int(v.sum()),median=np.median(v))
    return out


def disks(rows):
    result = {}
    for source,variant,law in sorted(set((r["source"],r["variant"],r["law"]) for r in rows)):
        group = [r for r in rows if (r["source"],r["variant"],r["law"])==(source,variant,law)]
        result[f"{source}_{variant}_{law}"] = scores([t for r in group for t in r["trials"]])
    return result


def trims(rows):
    result = {}
    for variant in ("desk","faster"):
        group = [r for r in rows if r["variant"]==variant]
        data = {}
        for label in ("original","low","high","weak"):
            trials = [t for r in group for test in r["panels"][label] for t in test["trials"]]
            center = [t for r in group for t in r["panels"][label][1]["trials"]]
            data[label] = dict(all=scores(trials),center=scores(center))
        detail = []
        for r in group:
            base = r["panels"]["original"][1]
            nominal = base["trials"][10]
            detail.append(dict(body=r["body"],n=r["n"],offset=r["offset"],nominal=nominal["both"],
                               issued=base["issued"],measured=nominal["measured"],
                               center=scores(base["trials"])["both"]["through"]))
        result[variant] = dict(panels=data,selected=detail)
    return result


def main():
    files = [*model.VARIANTS,*["replay-"+name for name in model.VARIANTS],
             "flight","phase","slope","disk","trim"]
    archives = {name:load(name+".json.gz") for name in files}
    seconds = {name:x["cpu"] for name,x in archives.items()}
    report = dict(cpu=seconds,cpu_total=sum(seconds.values()),periods=model.PERIODS,
                  demand={law:[demand(n,law) for n in model.PERIODS] for law in BALLS},
                  capacity={k:capacity(v) for k,v in archives["phase"]["panels"].items()},
                  reissue={k:replay(archives["replay-"+k]["rows"]) for k in model.VARIANTS},
                  vertical={k:flights(v) for k,v in archives["flight"]["panels"].items()},
                  slope=[{k:v for k,v in r.items() if k not in ("rates","trials")} for r in archives["slope"]["rows"]],
                  disk=disks(archives["disk"]["rows"]),trim=trims(archives["trim"]["rows"]))
    with (model.ROOT/"summary.json").open("x") as f:
        json.dump(report,f,allow_nan=False,default=lambda x:x.tolist(),indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
