"""Regrade fixed physical archives by ordinary next-offer exposure and terminal fixture timing."""

from collections import Counter
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt39_opportunity_map import projected_height

ROOT=Path("artifacts/tt113_outgoing_families")
ORIGINAL=Path("artifacts/tt107_continued_interception/live.json.gz")
OLD=Path("artifacts/tt55_paired_afterstate")


def receiver():
    d=_read(ORIGINAL); bins={};collisions=[]; zeros=[];p=0
    for i,(card,row) in enumerate(zip(d["cards"],d["rows"],strict=True)):
        if row["score"]["learner"]==0:zeros.append(dict(id=card["id"],delivered=bool(row["placements"]["delivered"])))
        for o in row["placements"]["delivered"]:
            h=projected_height(o["receive_line"]);x=o["receive_line"]["xyz"][0]
            name=("center-low" if abs(x)<.1 else "other-low") if h<1. else "transition" if h<1.047 else "ordinary"
            stage="first" if not o["leg"] else "late" if o["leg"]>=15 else "middle"
            b=bins.setdefault(name,{"all":Counter(),"first":Counter(),"middle":Counter(),"late":Counter()})
            for scope in ("all",stage):
                b[scope]["offered"]+=1;b[scope]["returned"]+=int(o["near_landed"])
                if not o["near_landed"]:b[scope]["touch_miss"]+=bool(o["near_contact"])
        end=row["events"][-1]
        if end.get("reason")=="fixture_contact":
            ev=row["events"][-2];o=row["placements"]["delivered"][-1]
            c=o["near_contact"];v=ev["incoming"]; p0=ev["ball"]; time=-p0[1]/v[1] if v[1]>0 else None
            z=None if time is None else p0[2]+time*v[2]-4.905*time*time
            collisions.append(dict(index=i,id=card["id"],own=row["score"]["learner"],
                collider=ev["collider"],xyz=p0,before_velocity=v,near_blade_contact=c,
                seconds_after_near_blade=None if c is None else ev["time"]-c["time"],
                notional_net_height_m=z,near_bounce=o["near_bounce"],fixture_event=ev))
        p+=row["score"]["learner"]
    total=sum(v["all"]["offered"] for v in bins.values()); ordinary=bins["ordinary"]["all"]
    late=[sum(v["late"][k] for v in bins.values()) for k in ("offered","returned")]
    lowmiss=sum(bins[k]["all"]["offered"]-bins[k]["all"]["returned"] for k in ("center-low","other-low"))
    hazard={k:float(q) for k,q in dict(all=p/total,perfect_low_other_unchanged=(p+lowmiss)/total,
                                      ordinary=ordinary["returned"]/ordinary["offered"],late=late[1]/late[0]).items()}
    op=dict(early_zero=len(zeros),zero_after_delivery=sum(r["delivered"] for r in zeros),total_offers=total,total_earned=p,
            kinds=bins,terminal_collider=dict(Counter(x["collider"] for x in collisions)),
            before_blade=sum(x["near_blade_contact"] is None for x in collisions),collisions=collisions,
            constant_hypothetical_hazard=hazard,constant_independent_100_step_scale={k:v**100 for k,v in hazard.items()},
            caveat="Constant hazards are a scale illustration only. Actual conditional state, bank changes, repeated release contexts and outgoing actions strongly correlate the legs, so these powers are not a forecast or a guarantee.")
    return op


def archive_pair(data):
    a=np.array([[[o["geometry"][0] for o in arm] for arm in r["branches"]] for r in data])
    old=a>=1.047; contrasts=old[:,1].astype(float)-old[:,0]
    reality={}
    n=len(data); key=np.random.default_rng(113916).integers(0,n,(50000,n))
    for level,f in (("ordinary",old),("height",a)):
        a03=f[:,:,:3].mean(2);a36=f[:,:,3:].mean(2)
        choices=[np.sign(a03[:,1]-a03[:,0]),np.sign(a36[:,1]-a36[:,0])]
        gain=np.mean([.5*choices[0]*contrasts[:,3:].mean(1),.5*choices[1]*contrasts[:,:3].mean(1)],axis=0)
        reality[level]=dict(mean=float(gain.mean()),interval_q95=np.quantile(gain[key].mean(1),[.025,.975]).tolist(),
                            fraction_nonordinary_avoided=float(gain.mean()/(1-old.mean())))
    q=(old.mean(2).max(1)-old.mean((1,2))).mean()
    return dict(independent_forks=n,each_draws=6,matched_native_draw_pairs=int(contrasts.size),
                old_new_ordinary_rates=old.mean(axis=(0,2)).tolist(),positive_draw_replacements=int((contrasts>0).sum()),
                negative_draw_replacements=int((contrasts<0).sum()),split_half_actual=reality,
                hindsight_best_pair_mean=float(q),hindsight_fraction_nonordinary_avoided=float(q/(1-old.mean())))


def run():
    values={name:_read(OLD/(name+".json.gz"))["rows"] for name in ("train","held")}
    report=dict(source_96=_hash(ORIGINAL),source_prior={k:_hash(OLD/(k+".json.gz")) for k in values},actual_96=receiver(),
                physical_paired={k:archive_pair(v) for k,v in {**values,"all":values["train"]+values["held"]}.items()})
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(ROOT/"archive-ceiling.json",report)


if __name__=="__main__":run()
