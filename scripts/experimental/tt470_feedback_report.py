"""Score all TT470 physical samples and independently reissue one representative pair."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from collections import Counter

import numpy as np

from . import tt470_feedback_search as course
from .tt459_combined_report import verify_native
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = course.ROOT
prior = course.baseline.prior


def read(tag, expected):
    data = _read(ROOT/(tag+".json.gz"))
    assert data["tag"]==tag and data["plan"]==_hash(course.PLAN)
    assert [r["id"] for r in data["rows"]]==[c["id"] for c in expected]
    for z in data["rows"]:
        p=z["point"];r=z["score"];g=prior.grade(p)
        assert p["id"]==z["id"] and r["terminal"]==prior.native_point(p["events"])
        assert all(r[k]==v for k,v in g.items())
    return data["rows"]


def measures(rows):
    a=[r["score"] for r in rows]
    n=[r["own"] for r in a]
    return dict(n=len(n),legal=sum(n),median=median(n),zeros=n.count(0),maximum=max(n),
                at_least_five=sum(x>=5 for x in n),at_least_ten=sum(x>=10 for x in n),
                offered=sum(r["offers"] for r in a),opening_delivered=sum(r["opening"] is not None for r in a),
                opening_paid=sum(r["opening"]==1. for r in a),powered=sum(r["powered"] for r in a),
                won_on_return=sum(r["won_on_return"] for r in a))


def exact(p):
    return {prior.arrival(p["events"],v):r["legal"] for v,r in
            zip(p["placements"]["delivered"],rally_outcomes(p["events"]),strict=True)}


def paired(a,b):
    out=[]
    for z,t in zip(a,b,strict=True):
        assert z["id"]==t["id"]
        x,y=z["point"],t["point"]
        ob,oa=map(exact,(x,y))
        common=ob.keys() & oa.keys()
        first_a=next(iter(ob),None);first_b=next(iter(oa),None)
        paid=z["score"]["opening"],t["score"]["opening"]
        different=next((i for i,(a,b) in enumerate(zip(x["actions"],y["actions"])) if a!=b),None)
        out.append(dict(id=z["id"],before=z["score"],after=t["score"],changed_commands=y["residual"]!=[],
                        first_command_difference=different,exact_opening=first_a==first_b,
                        before_opening_fingerprint=first_a,after_opening_fingerprint=first_b,
                        common_receipts=len(common),same_incoming_saved=sum(not ob[k] and oa[k] for k in common),
                        same_incoming_lost=sum(ob[k] and not oa[k] for k in common),
                        exact_opening_save=paid==(0.,1.) and first_a==first_b,
                        exact_opening_loss=paid==(1.,0.) and first_a==first_b,
                        changed_actual_game=x["events"]!=y["events"],
                        cpu_seconds=z["cpu_s"]+t["cpu_s"]))
    return out


def selection(p):
    out=[]
    for path in sorted(ROOT.glob("wave*-d*-*.json.gz")):
        tag=path.name.removesuffix(".json.gz")
        d=_read(path)
        assert len(d["rows"])==course.BATCH
        assert d["plan"]==_hash(course.PLAN)
        out.extend(d["rows"])
    assert len(out)==course.WAVES*course.DIRECTIONS*course.BATCH*2
    return out


def summarize():
    p=_read(course.PLAN);model=_read(course.MODEL)
    assert model["plan"]==_hash(course.PLAN)
    base=read("held-entry",p["held"]);learned=read("held-learned",p["held"])
    held=paired(base,learned)
    retention=read("retention-learned",p["retention"])
    archive={r["id"]:r for r in _read(course.baseline.ROOT/"fresh-games.json.gz")["rows"]}
    checks=[]
    for r in retention:
        q=archive[r["id"]]["after"]
        s=prior.compact(r["point"])
        checks.append(dict(id=r["id"],before=q["grade"],after=s["grade"],original_actions_and_native_events=s==q,
                           activation=r["score"]["active_ticks"]))
    dev=[read("development-zero",p["development"])]
    dev.extend(read(f"development-{i}",p["development"]) for i in range(course.WAVES))
    practice=selection(p)
    batches=practice+sum(dev,[])+base+learned+retention
    report=dict(model_sha256=_hash(course.MODEL),held=held,retention=checks,
                exposure={w:{role:measures([r for c,r in zip(p["held"],rows,strict=True) if c["exposure"]==w])
                             for role,rows in (("entry",base),("learned",learned))} for w in course.WIDTHS},
                entry=measures(base),learned=measures(learned),
                exact_opening_saved=sum(r["exact_opening_save"] for r in held),
                exact_opening_lost=sum(r["exact_opening_loss"] for r in held),
                paid_any_opening_changes=sum(r["before"]["opening"]!=r["after"]["opening"] for r in held),
                same_incoming_saved=sum(r["same_incoming_saved"] for r in held),
                same_incoming_lost=sum(r["same_incoming_lost"] for r in held),
                development=[measures(r) for r in dev],retained_paid=sum(r["after"]["opening"]==1. for r in checks),
                held_physically_changed=sum(r["changed_actual_game"] for r in held),
                train_games=len(practice),training_unique_launches=len({r["id"] for r in practice}),
                total_games=len(batches),controls=sum(len(r["point"]["actions"]) for r in batches),
                physical_game_cpu_s=sum(r["cpu_s"] for r in batches))
    _write(ROOT/"results.json",report)
    return report


def reissue(core):
    q=summarize()
    i=max(range(len(q["held"])),key=lambda i:(q["held"][i]["exact_opening_save"],
          q["held"][i]["same_incoming_saved"],abs(q["held"][i]["after"]["own"]-q["held"][i]["before"]["own"])))
    p=_read(course.PLAN);c=p["held"][i]
    course.m.worker([core]);world=course.m.WORLD[0]
    files={role:ROOT/(role+".json.gz") for role in ("held-entry","held-learned")}
    receipts={}
    for role,f in files.items():
        row=_read(f)["rows"][i]["point"]
        receipts[role]=verify_native(world,c,p["shots"][str(c["id"])],row)
    _write(ROOT/"native-reissue.json",dict(id=c["id"],source={k:_hash(v) for k,v in files.items()},
                                            index=i,receipts=receipts))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("report","reissue"));cli.add_argument("--core",type=int,default=2)
    a=cli.parse_args()
    if a.stage=="reissue":
        reissue(a.core)
    else:
        q=summarize();print(q["entry"],q["learned"],q["same_incoming_saved"],q["same_incoming_lost"])
