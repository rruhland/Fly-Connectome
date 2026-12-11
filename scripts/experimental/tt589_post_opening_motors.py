"""Learn when two genuinely transferred direct movements help other reached continuations."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt587_motor_discovery as old
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt589_post_opening_motors")
PLAN = ROOT / "protocol.json"


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        return _read(PLAN)
    prior = old.seal()
    excluded = {c["parent_id"] for c in prior["develop"]+prior["held"]}
    cases = [c for c in old.history.check()["practice"] if c["parent_id"] not in excluded and c["leg"]>=1]
    if len({c["parent_id"] for c in cases})!=len(cases):
        raise ValueError("Non-independent parent allocation")
    cases.sort(key=lambda c:digest_json([589121,c["id"]]))
    # Allocate representatives at both widths and both public outcomes to each split.
    groups = {}
    for c in cases:
        z = _read(old.history.dest(c,0))
        groups.setdefault((c["width"],z["target"]["legal"]),[]).append(c)
    fit = []
    held = []
    for group in groups.values():
        n = round(len(group)*.60)
        fit.extend(group[:n])
        held.extend(group[n:])
    sources = [old.file("held",2,"warm",1),old.file("held",5,"warm",3)]
    laws = [_read(p)["law"] for p in sources]
    p = dict(fit=fit,held=held,laws=laws,origins={str(p):_hash(p) for p in sources}, source=_hash(Path(__file__)),
             goal="Only previously reached continuations, excluding every TT587 parent. Reuse the two acquired movements "
                  "that independently crossed widths. Learn one shallow camera/body decision tree under asymmetric current "
                  "loss, then test it on the previously allocated holdout with actual paired direct control. "
                  "Require at least two newly legal held shots, no prior legal held shot spoiled and no decline in following "
                  "legal returns before moving to a full game. Populations are conditional on reaching a continuation.")
    _write(PLAN,p)
    return p


def play(core):
    p=seal()
    if p["source"] != _hash(Path(__file__)):
        raise ValueError("Changed sealed method")
    a=old.history.A
    a.S.C.worker([core])
    for stage in ("fit","held"):
        for i,c in enumerate(p[stage]):
            dest=ROOT/f"{stage}-{i:02d}.json.gz"
            if dest.exists():
                continue
            archived=_read(old.history.dest(c,0))
            with patch.object(a.S.M.C.core,"draw",a.DRAW),a.S.C.NEAR.local.partner.enabled([]):
                snap=a.snapshot(c)
                base=a.branch(c,"zero",None,{},snap)
                if any(base[k]!=archived[k] for k in ("target","actual_suffix","events","placements","cut")):
                    raise ValueError("Literal baseline failed to reproduce")
                options=[]
                for law in p["laws"]:
                    with patch.object(a.skill,"direct",old.Feedback(law)):
                        result=a.branch(c,"paired",None,{"paired":None},snap)
                    if result["cut"]!=base["cut"] or result["unresolved"]:
                        raise ValueError("Invalid matched motor trial")
                    options.append(result)
                _write(dest,dict(id=c["id"],leg=c["leg"],base=base["target"],cut=base["cut"],options=options))
                print(stage,c["id"],base["target"]["legal"],[(q["scorable"],q["target"]["legal"]) for q in options],flush=True)


def samples(p,stage):
    rows=[]
    for i,c in enumerate(p[stage]):
        z=_read(ROOT/f"{stage}-{i:02d}.json.gz")
        rows.append(dict(id=c["id"],x=old.memory.public_state(z["cut"]),ys=[z["base"]]+[q["target"] for q in z["options"]],
                         matched=[True]+[q["scorable"] for q in z["options"]]))
    return rows


def leaf(rows):
    best=dict(mode=0,gain=0.)
    for mode in (1,2):
        if not all(r["matched"][mode] for r in rows):
            continue
        rescued=sum(r["ys"][mode]["legal"] and not r["ys"][0]["legal"] for r in rows)
        spoiled=sum(not r["ys"][mode]["legal"] and r["ys"][0]["legal"] for r in rows)
        ahead=sum(int(r["ys"][mode]["next_legal"] is True)-int(r["ys"][0]["next_legal"] is True) for r in rows)
        if rescued>=2 and spoiled==0 and rescued+.1*ahead>best["gain"]:
            best=dict(mode=mode,gain=rescued+.1*ahead)
    return best


def tree(rows,depth=0):
    best=leaf(rows)
    if depth==2 or len(rows)<10:
        return best
    # Only fixed quartile cuts; use just fit observations to choose a split.
    for j in range(len(rows[0]["x"])):
        for split in np.unique(np.quantile([r["x"][j] for r in rows],[.25,.5,.75])):
            left=[r for r in rows if r["x"][j]<=split]
            right=[r for r in rows if r["x"][j]>split]
            if min(len(left),len(right))<5:
                continue
            children=[leaf(left),leaf(right)]
            gain=sum(t["gain"] for t in children)-.5
            if gain>best["gain"]:
                best=dict(j=j,cut=float(split),gain=gain,children=children)
    if "j" in best:
        j,cut=best["j"],best["cut"]
        best["children"]=[tree([r for r in rows if (r["x"][j]>cut)==side],depth+1) for side in (False,True)]
    return best


def choose(model,x):
    while "j" in model:
        model=model["children"][int(x[model["j"]]>model["cut"])]
    return model["mode"]


def report():
    p=seal()
    model=tree(samples(p,"fit"))
    _write(ROOT/"checkpoint.json",model)
    out={}
    for stage in ("fit","held"):
        rows=samples(p,stage)
        counts=dict(n=len(rows),default_legal=0,selected_legal=0,saves=0,losses=0,edits=0,
                    base_follow=0,selected_follow=0,unmatched_selected=0,both_new_options_fail=0,available_repairs=0)
        for r in rows:
            k=choose(model,r["x"])
            a,b=r["ys"][0],r["ys"][k]
            counts["available_repairs"]+=int(not a["legal"] and any(v["legal"] and r["matched"][j] for j,v in enumerate(r["ys"])))
            counts["both_new_options_fail"]+=int(not a["legal"] and not any(v["legal"] for v in r["ys"]))
            counts["edits"]+=int(k!=0)
            counts["unmatched_selected"]+=int(not r["matched"][k])
            counts["default_legal"]+=int(a["legal"]);counts["selected_legal"]+=int(b["legal"])
            counts["saves"]+=int(b["legal"] and not a["legal"] and r["matched"][k])
            counts["losses"]+=int(a["legal"] and not b["legal"])
            counts["base_follow"]+=int(a["next_legal"] is True);counts["selected_follow"]+=int(b["next_legal"] is True)
        out[stage]=counts
    v=out["held"]
    out["advance"]=v["saves"]>=2 and v["losses"]==0 and v["selected_follow"]>=v["base_follow"] and not v["unmatched_selected"]
    _write(ROOT/"results.json",out)
    print(out)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("seal","play","report"))
    cli.add_argument("--core",type=int,default=1)
    args=cli.parse_args()
    play(args.core) if args.stage=="play" else globals()[args.stage]()
