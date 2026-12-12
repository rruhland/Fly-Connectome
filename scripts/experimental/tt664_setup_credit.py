"""Audit a delayed placement measurement from public optics and a training-model proxy."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from time import process_time
import numpy as np

from . import tt659_late_confirmation as live, tt661_return_geometry as archive
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path("artifacts/tt664_setup_credit")
PLAN = ROOT/"protocol.json"
D = archive.D
OLD = live.old
PUBLIC = ("central","deep","setup")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    live.check()
    p = _read(archive.PAIRS/"protocol.json")
    used = {c[k] for c in p["cases"] for k in ("id","parent_id")}
    plan = archive.T.B.INDEX
    sets = {}
    for i in range(32):
        for j in range(4):
            sets[f"paired/{i}/{j}"] = [archive.PAIRS/f"branch-{i:02}-{role}-{j}.json.gz" for role in archive.MODES]
    for i,c in enumerate(_read(plan)["rows"]):
        if {c["id"],c["parent"]}.isdisjoint(used):
            sets[f"practice/{i}"] = [archive.T.B.source(i,j) for j in range(13)]
    all_old = used|{c[k] for c in _read(plan)["rows"] for k in ("id","parent")}
    for c in _read(live.PLAN)["cases"]:
        i = c["id"]
        assert i not in all_old
        sets[f"later/{i}"] = [OLD.history.ROOT/f"{i}-{r}.json.gz" for r in ("stock","overlap")]
        sets[f"later/{i}"].extend([OLD.ROOT/f"{i}-prior.json.gz",live.ROOT/f"{i}-late.json.gz"])
    paths = [Path(__file__),live.PLAN,archive.PLAN,archive.PAIRS/"protocol.json",plan,
             *[f for values in sets.values() for f in values]]
    _write(PLAN,dict(groups={k:list(map(str,a)) for k,a in sets.items()},
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Astra exploratory result from TT582 and disjoint TT573 cases. For legal, answered shots "
               "only, read the last visible outbound position beyond the net before reversal. Compare y-|x|, "
               "y, and -|x| on actually different next outcomes within matched arrivals. Independent check "
               "on TT659, TT648, TT612 and stock openings. Also test whether the nominal best crossing "
               "y-|x| in TT641 predicts pair order of that optical reading given the actual issued commands. "
               "This is training feedback only. Do not drop legal winners from any arm score.",
        gate="For the independent 24 openings require >=5 matched groups with both labels, >=65 percent "
             "mean within-group concordance for setup and >=70 percent pair concordance of the model proxy "
             "with optics where both modeled legal and measured difference exceeds 0.05 m (>=10 pairs). "
             "Otherwise do not optimize this nominal feedback without further evidence."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def setup(observations):
    last = None
    for v in observations:
        x = v["x"]
        if not x:
            continue
        if x[4]>.85 and x[1]>0.:
            last = x
        if last is not None and x[4]<-.85:
            return dict(setup=last[1]-abs(last[0]),central=-abs(last[0]),deep=last[1])
    return None


def proxy(rows,grader,limits):
    anchor = rows[2]
    out = []
    for v in rows:
        assert v["cut"]==anchor["cut"]
        # TT612 overlap acts before +10. Only the pre-cue history is shared.
        h = anchor["history"][:-11]+v["public_suffix"][:11]
        assert len(h)==D.T.WINDOW+1
        ref = np.array(h[-1]["ref"])
        path = D.T.fast.nominal.goals(ref,np.array(v["actual_suffix"][10:31]),*limits)
        D.T.fast.load_state(grader,h,D.T.WINDOW)
        loss,ok,_,scores,_ = grader.trial([path],long=True)
        out.append(dict(model=float(scores[0,7]-abs(scores[0,6])) if ok[0] else None,cost=float(loss[0])))
    return out


def measures(groups):
    count = sum(len(g) for g in groups)
    mixed = [g for g in groups if len({v["paid"] for v in g})==2]
    result = {}
    for k in PUBLIC:
        concordance = []
        for group in mixed:
            contrasts = [a[k]-b[k] for a in group for b in group if a["paid"] and not b["paid"]]
            concordance.append(np.mean(np.sign(contrasts))*.5+.5)
        ranked = [sorted(g,key=lambda v:v[k]) for g in groups if len(g)>=2]
        result[k] = dict(mean=float(np.mean(concordance)) if concordance else None,
                        favor=sum(bool(x>.5) for x in concordance),pairs=len(ranked),
                        high=sum(g[-1]["paid"] for g in ranked),low=sum(g[0]["paid"] for g in ranked))
    return dict(n=count,mixed=len(mixed),stats=result)


def report():
    p = check()
    groups = {}
    start = process_time()
    limits = D.prior.limits()
    miss = 0
    with D.E.grade_environment() as grader:
        for name,files in p["groups"].items():
            records = [_read(Path(f)) for f in files]
            assert len({v["target"]["incoming"] for v in records})==1
            extra = proxy(records,grader,limits) if name.startswith("later/") else [{}]*len(records)
            group = []
            for i,(r,z) in enumerate(zip(records,extra,strict=True)):
                target = r["target"]
                if not target["legal"] or not target["powered"] or target["next_legal"] is None:
                    continue
                obs = setup(r["public_suffix"])
                if obs is None:
                    miss += 1
                    continue
                group.append(dict(obs,**z,paid=target["next_legal"],index=i))
            groups[name] = group
    out = {k:measures([g for name,g in groups.items() if name.startswith(k+"/")])
           for k in ("paired","practice","later")}
    model = [float((a["setup"]-b["setup"])*(a["model"]-b["model"])>0)
             for k,g in groups.items() if k.startswith("later/") for a,b in combinations(g,2)
             if a["model"] is not None and b["model"] is not None and abs(a["setup"]-b["setup"])>.05]
    x = out["later"]
    advance = x["mixed"]>=5 and x["stats"]["setup"]["mean"]>=.65 and len(model)>=10 and sum(model)>=.7*len(model)
    stats = dict(out,comparisons=len(model),correct=int(sum(model)),advance=advance,missing=miss,
                 cpu=process_time()-start)
    print(stats)
    _write(ROOT/"summary.json",dict(stats,protocol=_hash(PLAN),rows=groups))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","report"])
    design() if ap.parse_args().mode=="design" else report()
