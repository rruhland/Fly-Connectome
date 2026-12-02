"""Compare intact learned policies on physically identical wider TT263 opportunities."""
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata

from . import tt260_reachable_transfer as base, tt264_reactive_games as parent
from . import tt263_reactive_opponent as opponent, tt263_reactive_native_audit as audit
from . import tt263_reactive_commission as qual
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt270_wider_policy_overlap")
PLAN=ROOT/"protocol.json"
OUT=ROOT/"results.json"
PRIMARY=("entry",*base.AGES)
ARCHIVE={"entry":parent.ROOT/"entry.json.gz","carried":parent.ROOT/"carried.json.gz"}
ARCHIVE_AUDIT={"entry":opponent.ROOT/"entry-native-audit.json.gz",
               "carried":parent.ROOT/"carried-native.json.gz"}
AUDITS={**ARCHIVE_AUDIT, **{a:ROOT/(a+"-native.json.gz") for a in base.AGES}}


def seal():
    fixed=_read(parent.PLAN)
    path=Path(opponent.__file__).resolve().relative_to(Path.cwd())
    if fixed["opponent"]!=_hash(path) or fixed["atlas"]!=_hash(opponent.ATLAS) or fixed["routes"]!=_hash(opponent.ROUTES):
        raise ValueError("Reference games belong to another actual TT263 implementation")
    cards=fixed["assessment"]
    trained=set()
    for f,d in base.ancestry():
        trained.update(c["id"] for c in d["cards"][:len(d["rows"])])
    for f in base.SCHOOLS:
        trained.update(c["id"] for c in base.rosters(_read(f)))
    frames=base.LEARNER.course.mpc.measured_launches(base.bench.FEEDS)

    def fingerprint(i):
        return tuple(x for k,x in sorted(frames[i].items()) if k!="id")
    held={c["id"]:fingerprint(c["id"]) for c in cards}
    used={fingerprint(i) for i in trained if i in frames}
    overlap=[i for i,x in held.items() if x in used or i in trained]
    if len(cards)!=12 or len(held)!=12 or len(set(held.values()))!=12 or overlap:
        raise ValueError(f"TT264 measured-start overlap must be resolved against new-held cards first {overlap!r}")
    entry,carried=(_read(ARCHIVE[k]) for k in ARCHIVE)
    for role,d in zip(ARCHIVE,(entry,carried),strict=True):
        a=_read(ARCHIVE_AUDIT[role])
        if len(d["rows"])!=12 or d["cards"]!=cards or a["source_sha256"]!=_hash(ARCHIVE[role]):
            raise ValueError("Missing exact reference outcomes on the whole TT264 archival panel")
    states=base._read(base.PLAN)["status"]
    selectors=(
        path,opponent.ATLAS,opponent.ROUTES,
        qual.PLAN,parent.PLAN,base.PLAN,*base.LINEAGE,*base.SCHOOLS,*base.LABELS.values(),
        *(base.bank(p) for p in base.SOURCE.values()),*ARCHIVE.values(),*ARCHIVE_AUDIT.values(),
        Path(__file__).resolve().relative_to(Path.cwd()))
    p=dict(schema="tt270-intact-frozen-wider-complement-v1",assessment=cards,states=states,
           inputs={str(f):_hash(f) for f in selectors},realized_receiving_profile=opponent.PROFILE,
           held_release_fingerprints={str(k):list(v) for k,v in held.items()},
           measured_practice_overlap=overlap,
           objective="Use the same 12 archived TT264 assignments and exactly the TT260 frozen motor banks "
                     "plus full learned reuse priorities, no new training or shot changes. Calibration and "
                     "old TT264 audiences may know this roster but neither TT260 ancestry trained any "
                     "of its exact measured start coordinates, velocities or spins. Report reference TT264 "
                     "entry as the primary comparator, its carried model as a secondary archived contrast.",
           match_rule="Physical equality is the same release and delivery ordinal plus exact native far contact, "
                      "legal near bounce and upstream receive-line record. Preserve common openings vs "
                      "later diverging shots. Report actual timing-supported sector from independent native "
                      "paths separately from requested and selected sectors and pre-patch contact censoring. "
                      "Only verified actual left or right paths may count as complementary wing rescues.",
           promotion="Require answered same-shot wing conversions uniquely supplied by two different "
                     "policies on opposite wings and distinct releases. Keep the full intersection size, "
                     "shared failure and no-op counts. An upper bound from score unions is not an observed "
                     "mixed policy. Keep all policy-level wins, losses and ties separately from exact shots. "
                     "Correlations are descriptive, computed on actual common observations only.")
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError("Changed the prospectively sealed overlap screen")
    _write(PLAN,p)
    print("TT270 sealed", [c["id"] for c in cards], flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(p))!=v for p,v in p["inputs"].items()):
        raise ValueError("A frozen memory, reference tape, or actual opponent changed")
    return p


def run(role):
    p=checked()
    out=ROOT/(role+".json.gz")
    state=p["states"][role]
    if out.exists():
        d=_read(out)
        if (d["cards"]!=p["assessment"] or d["carry_sha256"]!=_hash(base.SOURCE[role])
                or any(r["tt270"]!=state for r in d["rows"])):
            raise ValueError("Saved group is from a different policy or docket")
        if len(d["rows"])==len(p["assessment"]):
            return
    prior=_read(base.LABELS[role])
    model=base.LEARNER.course.mpc
    original=model.play

    def actor(*a,**k):
        return base.course.base.Player(*a,prior_examples=prior,**k)

    def instrument(*a,**k):
        m=a[10]
        if base.digest_json(base.labels(m))!=state["cache_digest"]:
            raise ValueError("Restored the wrong outcome table")
        r=original(*a,**k)
        if (r["memory"]["before"]!=state["bank"] or r["memory"]["after"]!=state["bank"]
                or base.course.base.examples([r]) or base.digest_json(base.labels(m))!=state["cache_digest"]):
            raise ValueError("Unfrozen source or altered outcome table")
        r["tt270"]=state
        print("TT270",role,a[7]["id"],r["score"]["learner"],r["score"]["opponent"],flush=True)
        return r

    def verify(a,before,c,row,profile,cap):
        base.validate_row(a,before,c,row,profile,cap)
        for j,d in enumerate(row["placements"]["requested"]):
            if d["portfolio"]!=opponent.portfolio(c,j):
                raise ValueError("Request was not the same independent TT263 portfolio")
            i=d["selected_index"]
            if i is not None:
                choice=d["portfolio"][i]
                if choice["sector"]!=d["selected_sector"] or choice["target"]!=d["selected_target"]:
                    raise ValueError("Invalid physically selected candidate")

    args=Namespace(n=len(p["assessment"]),mode="frozen",deck="assessment",cap=240,
                   feeds=base.bench.FEEDS,resume=out.exists())
    with (patch.object(base,"opp",opponent),patch.object(base.bench,"full",opponent),
          patch.object(base.bench,"validate_row",verify),patch.object(model,"play",instrument)):
        base.bench.evaluate(args,base.SOURCE[role],PLAN,out,actor=actor)


def replay(role):
    checked()
    src=ROOT/(role+".json.gz")
    if AUDITS[role].exists():
        if _read(AUDITS[role])["source_sha256"]!=_hash(src):
            raise ValueError("Native audit is for a different physical tape")
        return
    audit.run(src,AUDITS[role])


def correlate(a,b,rank=False):
    x,y=np.asarray(a,float),np.asarray(b,float)
    if len(x)<2 or np.ptp(x)==0. or np.ptp(y)==0.:
        return None
    if rank:
        x,y=rankdata(x),rankdata(y)
    return float(np.clip(np.corrcoef(x,y)[0,1],-1.,1.))


def actual_docs():
    p=checked()
    docs,audits={},{}
    for role,s in {**ARCHIVE,**{a:ROOT/(a+".json.gz") for a in base.AGES}}.items():
        d=_read(s)
        native=_read(AUDITS[role])
        if (d["cards"]!=p["assessment"] or len(d["rows"])!=12
                or len(native["rows"])!=12 or native["source_sha256"]!=_hash(s)):
            raise ValueError("A whole paired cohort or independent native actual audit is incomplete")
        for c,r,n in zip(d["cards"],d["rows"],native["rows"],strict=True):
            if c!=n["card"] or base.digest_json([r[k] for k in ("events","placements","score")])!=base.digest_json([n[k] for k in ("events","placements","score")]):
                raise ValueError("Native audit failed to reproduce a fixed role's tape")
        docs[role]=d
        audits[role]=native
    return p,docs,audits


def actual_by_offer(d):
    rows={}
    for c,r in zip(d["cards"],d["rows"],strict=True):
        for o in r["placements"]["delivered"]:
            k=(c["id"],o["leg"],base.fingerprint(o))
            rows[k]=dict(paid=bool(o["near_landed"]),touch=bool(o["near_contact"]),
                        answered=bool(o["near_landed"] and len(r["placements"]["delivered"])>o["leg"]+1),
                        chosen=o.get("selected_sector"))
    return rows


def receipts(d,n):
    out=actual_by_offer(d)
    for c,run in zip(d["cards"],n["rows"],strict=True):
        by_leg={r["leg"]:r for r in run["replies"] if r["legal_delivery"]}
        for o in run["placements"]["delivered"]:
            q=by_leg[o["leg"]]
            k=(c["id"],o["leg"],base.fingerprint(o))
            out[k].update(actual=q["actual_sector"],certified=bool(q["actual_physical_support"]),
                          zone_xyz=None if q["actual_physical_support"] is None else q["actual_physical_support"]["state"][1:4])
    return out


def physical_sector(values):
    known={e["actual"] for e in values if e["certified"]}
    return next(iter(known)) if len(known)==1 else "unobserved" if not known else "inconsistent"


def exact_report(stores,names):
    group=[stores[k] for k in names]
    common=set.intersection(*(set(q) for q in group))
    counts=defaultdict(Counter)
    vectors=[[] for _ in group]
    table=[]
    hist=Counter()
    for key in sorted(common):
        rows=[c[key] for c in group]
        region=physical_sector(rows)
        score=[r["paid"] for r in rows]
        pattern="".join(str(int(w)) for w in score)
        age="opening" if key[1]==0 else "later"
        for i,w in enumerate(score):
            vectors[i].append(w)
        counts[f"{age}/{region}"][pattern]+=1
        choices=sorted({r["chosen"] for r in rows if r["chosen"]})
        hist[pattern]+=1
        table.append(dict(release=key[0],leg=key[1],incoming=key[2],actual_sector=region,
                          selected_sectors=choices,touched=[x["touch"] for x in rows],
                          paid=score,answered=[x["answered"] for x in rows]))
    disagreements=[x for x in table if len(set(x["paid"]))>1]
    wing=[x for x in disagreements if x["actual_sector"] in ("left","right")]
    return dict(roles=list(names),n=len(common),openings=sum(r["leg"]==0 for r in table),
                later=sum(r["leg"]>0 for r in table),physical_sector_and_stage={k:dict(v) for k,v in counts.items()},
                signatures=dict(hist),opportunity_correlation=correlate(*vectors) if len(group)==2 else None,
                any_policy_pays=sum(any(x["paid"]) for x in table),
                same_paid_counts=[sum(x["paid"][j] for x in table) for j in range(len(group))],
                exact=table,disagreements=disagreements,wing_disagreements=wing)


def complement(x):
    unique=defaultdict(list)
    for r in x["wing_disagreements"]:
        if sum(r["paid"])==1:
            i=r["paid"].index(True)
            if r["answered"][i]:
                unique[(r["actual_sector"],i)].append(r["release"])
    pairs=[dict(left=x["roles"][i],right=x["roles"][j],left_release=a,right_release=b)
           for (side,i),ls in unique.items() if side=="left"
           for (side,j),rs in unique.items() if side=="right" and i!=j
           for a in ls for b in rs if a!=b]
    return pairs


def report():
    p,d,n=actual_docs()
    offers={k:receipts(x,n[k]) for k,x in d.items()}
    by_age={}
    scores={}
    for k,a in d.items():
        scores[k]=[r["score"]["learner"] for r in a["rows"]]
        by_age[k]=dict(full=base.summarize(a["rows"]),selected_regions=parent.metrics(a)["sectors"],
                       native_realized_regions=audit.realized_pay(n[k]["rows"]),native=n[k]["summary"],
                       score_by_release=list(zip([c["id"] for c in a["cards"]],scores[k],strict=True)))
    pairs={}
    for a,b in combinations(d,2):
        k=f"{a}_vs_{b}"
        x=exact_report(offers,(a,b))
        x["paired_returns"]=base.paired_delta([j-i for i,j in zip(scores[a],scores[b],strict=True)])
        x["full_score_pearson"]=correlate(scores[a],scores[b])
        x["full_score_spearman"]=correlate(scores[a],scores[b],rank=True)
        pairs[k]=x
    primary=exact_report(offers,PRIMARY)
    out=dict(protocol=_hash(PLAN),cohorts=by_age,pairwise=pairs,primary_common=primary,
             full_four_way_common=exact_report(offers,tuple(d)),screen_complementary=complement(primary),
             conclusion="The union counts are an upper bound on this exact intersection, not the prospectively tested score of a selectable policy.")
    _write(OUT,out)
    print("TT270", {a:[v["full"]["own"],v["full"]["median"]] for a,v in by_age.items()},
          {k:[z["n"],len(z["wing_disagreements"])] for k,z in pairs.items()},
          "primary",primary["signatures"],"complement",out["screen_complementary"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","report",*base.AGES,*(a+"-native" for a in base.AGES)))
    a=parser.parse_args().stage
    if a in base.AGES:
        run(a)
    elif a.endswith("-native"):
        replay(a.removesuffix("-native"))
    else:
        globals()[a]()
