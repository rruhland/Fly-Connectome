"""Remove the exact retained paid search groups without replaying their training."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import tt130_search_transfer as upstream
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import identical
from .tt116_validate_memory import read_bank
from .tt111_course_report import paired_delta, summarize
from .tt80_course_report import matched_subset

ROOT = Path("artifacts/tt144_retained_ablation")
PLAN = ROOT / "protocol.json"
PRELIMINARY = ROOT / "initial-four-phases.json"
REPORT = ROOT / "report.json"
ARCHIVE = upstream.FINAL
TRAIN = upstream.course.OUT
TRAIN_PLAN = upstream.course.PLAN
FULL = upstream.ROOT / "ordinary-after-search.json.gz"
ORDINARY = upstream.standard.output("post288")
SEED = 14425219
GROUPS = ("direct", "matched")


def phase(k):
    return "opening" if k==1 else "early" if k<=5 else "established"


def paid_groups(rows, cards, start):
    result = {}
    for serial, (r,c) in enumerate(zip(rows,cards,strict=True),start+1):
        added = [v["tick"] for v in r["expanded"] if v["issued"]]
        paid = 0
        for j,o in enumerate(r["placements"]["delivered"]):
            if not o["near_landed"]:
                continue
            paid += 1
            far, near = o["far_contact"], o["near_contact"]
            picked = [t for t in added if far and near and far["step"]<=t<=near["step"]]
            key=("live",serial,paid)
            result[key]=dict(id=c["id"],leg=j+1,phase=phase(paid),selected_start_ticks=picked,
                             hit_step=near["step"] if near else None,far_step=far["step"] if far else None,
                             lane=o.get("observed_lane"))
        if paid!=r["score"]["learner"]:
            raise ValueError("The archive does not reproduce the source's actual own reward chronology")
    return result


def groups_with_positions(bank, ids):
    group = defaultdict(list)
    dims = upstream.basic.course.mpc.OPEN_NORM
    for i,(x,g,k) in enumerate(bank):
        if k not in ids:
            raise ValueError("Retained motor came from outside this chronological practice block")
        group[k].append((i,x*dims))
    output={}
    for k,a in group.items():
        slot = [v[0] for v in a]
        if slot!=list(range(slot[0],slot[-1]+1)):
            raise ValueError("A paid group is not consecutive in the learned bank")
        z=np.array([v[1] for v in a]); optical=np.clip((-1.53-z[:,1])/z[:,4],-.10,.48)
        output[k]=dict(ids[k],tag=list(k),count=len(a),slots=slot,midpoint=float(np.mean(slot)),
                       optical_station_s=optical.tolist(),median_inbound_height_m=float(np.median(z[:,2])))
    return output


def costs(a,b):
    if (a["count"],a["phase"])!=(b["count"],b["phase"]):
        return np.inf
    # Most important is recency, measured in games and surviving fragment slots.
    # Within a matching rally phase use measured approach phase, not exam outcomes.
    recency = abs(a["tag"][1]-b["tag"][1])/2 + abs(a["midpoint"]-b["midpoint"])/45
    turn = abs(np.log(a["leg"]/b["leg"]))
    optical = np.mean(abs(np.asarray(a["optical_station_s"])-b["optical_station_s"]))/0.10
    return float(recency+turn+optical)


def match_groups(all_groups):
    direct=[k for k,r in all_groups.items() if r["selected_start_ticks"]]
    ordinary=[k for k,r in all_groups.items() if not r["selected_start_ticks"]]
    rng=np.random.default_rng(SEED)
    cost=np.array([[costs(all_groups[a],all_groups[b]) for b in ordinary] for a in direct])
    i,j=linear_sum_assignment(cost+rng.random(cost.shape)*1e-9)
    pairs=[dict(direct=all_groups[direct[a]],matched=all_groups[ordinary[b]],cost=cost[a,b].item())
           for a,b in zip(i,j,strict=True)]
    assert len(pairs)==len(direct)==6
    return pairs


def bank_file(name):
    return ROOT/f"without-{name}-bank.json"


def exam_file(name):
    return ROOT/f"without-{name}.json.gz"


def checked_full():
    assignment, native, portable = map(_read,(TRAIN_PLAN,TRAIN,ARCHIVE))
    source = ARCHIVE.with_suffix(".npz")
    if (len(native["rows"])!=72 or not native["complete"] or portable["course"]!=_hash(TRAIN)
            or portable["protocol"]!=_hash(TRAIN_PLAN) or native["protocol"]!=_hash(TRAIN_PLAN)
            or portable["checkpoint_sha256"]!=_hash(source)
            or portable["checkpoint_sha256"]!=native["rows"][-1]["checkpoint_sha256"]
            or portable["cards"][upstream.course.BEGIN:]!=assignment["cards"]):
        raise ValueError("Expanded training does not match the completed 72-game export")
    with np.load(source) as z:
        rows=read_bank(z); serial=int(z["serial"])
    serial_ok=serial==portable["serial"]==assignment["carry_serial"]+len(native["rows"])==393
    if not serial_ok or len(rows)!=768 or upstream.basic.bank_model(rows,serial).priors.digest()!=portable["rows"][-1]["memory"]["after"]:
        raise ValueError("Starting memory or chronological serial differs")
    groups=groups_with_positions(rows,paid_groups(native["rows"],assignment["cards"],assignment["carry_serial"]))
    marked={k for k,v in groups.items() if v["selected_start_ticks"]}
    credit=portable["retained_credit"]
    if not len(marked)==credit["issued_during_achieved_approach_episodes_retained"]==6:
        raise ValueError("Selected grouping differs from source")
    if not sum(groups[k]["count"] for k in marked)==credit["issued_during_achieved_approach_fragment_slots"]==27:
        raise ValueError("Selected fragment count differs from source")
    return rows,serial,portable,groups


def seal():
    if PLAN.exists():
        return preflight()
    rows,serial,source,groups=checked_full()
    root=_read(upstream.PLAN)
    cards=root["assessment"]
    frozen={"ordinary":ORDINARY,"full_expanded":FULL}
    if set(c["id"] for c in cards)&set(c["id"] for c in source["cards"]):
        raise ValueError("Exam was in practice")
    for k,p in frozen.items():
        d=_read(p)
        if len(d["rows"])!=24 or d["cards"]!=cards or d["mode"]!="frozen":
            raise ValueError(f"Changed original frozen control {k}")
    if _read(FULL)["carry_sha256"]!=_hash(ARCHIVE):
        raise ValueError("The 187-return control is not the original unmodified bank")
    pairs=match_groups(groups)
    paths=(upstream.PLAN,TRAIN,TRAIN_PLAN,ARCHIVE,ARCHIVE.with_suffix(".npz"),ORDINARY,FULL)
    if PRELIMINARY.exists():
        paths+= (PRELIMINARY,)
    d=dict(assessment=cards,strict_overlap=root["overlap"],seed=SEED,serial=serial,match=pairs,
           source_groups=len(groups), source={str(p):_hash(p) for p in paths},banks={},
           rule="Remove 27 fragments from exactly six actual paid approached groups selected by extra search."
                " Compare removal of exactly matched counts per paid group and rally phase; controls are other groups from the same"
                " loaded survivor bank whose actual paid approach contained no selected extra move. The exact strata are opening,"
                " early (2–5), established (6+). Use Hungarian matching on recency,"
                " observed time-to-station and paid turn distance. Preserve relative sequence, motor values and main 393-game serial."
                " Do not backfill. Use the original frozen TT130 ordinary actor and all 24 original assigned held streams. The"
                " two published untouched full controls are shared by hash. Neither control has access to ablated exam results.")
    if PRELIMINARY.exists():
        d["revised_source_only_match"]="The archived four-bin draft demanded a 21-game and 447-slot age mismatch for one six-fragment group. Use the same whole count and established-rally phase with a continuous turn penalty and optical phase distance. No exam outcomes were inspected for this decision. The direct arm is unchanged and the original control variant had not been run."
    ROOT.mkdir(exist_ok=True)
    for k in GROUPS:
        p=bank_file(k)
        tags={tuple(g[k]["tag"]) for g in pairs}
        keep=[r for r in rows if r[2] not in tags]
        if len(tags)!=6 or len(keep)!=741:
            raise ValueError("Incorrect removal dose")
        model=upstream.basic.bank_model(keep,serial)
        sha=upstream.basic.course.save(model,p.with_suffix(".npz"))
        meta=dict(source,checkpoint_sha256=sha,rows=source["rows"][:-1]+[dict(memory=dict(after=model.priors.digest()))],
                  source_unchanged=_hash(ARCHIVE),removed_tags=sorted(tags))
        _write(p,meta)
        d["banks"][k]=dict(sha256=sha,metadata=_hash(p),memory=model.priors.digest())
    _write(PLAN,d)
    verify_ablation(d,rows)
    print("TT144 chronological group matches",[(a["direct"]["tag"],a["matched"]["tag"],a["direct"]["count"],round(a["cost"],3)) for a in pairs],flush=True)
    return d


def verify_ablation(d,rows):
    for k in GROUPS:
        p=bank_file(k)
        label={tuple(g[k]["tag"]) for g in d["match"]}
        with np.load(p.with_suffix(".npz")) as z:
            a=read_bank(z); n=int(z["serial"])
        if (n!=d["serial"] or len(a)!=741 or not all(identical(u,v) for u,v in zip(
                a,[r for r in rows if r[2] not in label],strict=True))):
            raise ValueError("Unexpected value, order or serial in removal")
        if d["banks"][k]["sha256"]!=_hash(p.with_suffix(".npz")) or d["banks"][k]["metadata"]!=_hash(p):
            raise ValueError("Changed reduction artefact")


def preflight():
    d=_read(PLAN)
    if any(v!=_hash(Path(k)) for k,v in d["source"].items()):
        raise ValueError("A sealed native source changed")
    with np.load(ARCHIVE.with_suffix(".npz")) as z:
        rows=read_bank(z)
    verify_ablation(d,rows)
    return d


def run(args):
    d=preflight()
    for name in GROUPS:
        out=exam_file(name)
        if out.exists():
            r=_read(out)
            if r["cards"]!=d["assessment"] or r["carry_sha256"]!=_hash(bank_file(name)):
                raise ValueError("Frozen ablation runner has the wrong starting inputs")
            if len(r["rows"])==24:
                continue
        args.resume=out.exists()
        upstream.basic.evaluate(args,bank_file(name),upstream.PLAN,out)


def report(*, direct_only=False):
    d=preflight(); expected=d["assessment"]
    subset_groups=("direct",) if direct_only else GROUPS
    files=dict(ordinary=ORDINARY,full=FULL,**{k:exam_file(k) for k in subset_groups})
    docs={k:_read(p) for k,p in files.items() if p.exists()}
    for name,p in docs.items():
        if p["cards"]!=expected or p["mode"]!="frozen" or p["cap"]!=240:
            raise ValueError("Different exam cards or opponent law")
        m=p["rows"][0]["memory"]["before"] if p["rows"] else None
        if name in GROUPS and m!=d["banks"][name]["memory"]:
            raise ValueError("Test did not read the prescribed reduced bank")
        assert all(r["memory"]["before"]==r["memory"]["after"]==m for r in p["rows"])
        assert all(r["shot"]==u["shot"] and r["opponent_seed"]==u["opponent_seed"]
                   for r,u in zip(p["rows"],docs["ordinary"]["rows"]))
        if name in GROUPS and len(p["rows"])==24:
            output=files[name].with_suffix("").with_suffix(".npz")
            source=bank_file(name).with_suffix(".npz")
            if _hash(output)!=p["checkpoint_sha256"]:
                raise ValueError("Completed exam has a different terminal receipt")
            with np.load(output) as result, np.load(source) as start:
                if int(result["serial"])!=int(start["serial"])+24 or not all(
                        identical(u,v) for u,v in zip(read_bank(result),read_bank(start),strict=True)):
                    raise ValueError("Examination edited learned content or lost chronological position")
    keys=("ordinary","full",*subset_groups)
    n=min(len(v["rows"]) for v in docs.values()) if len(docs)==len(keys) else 0
    if not n:
        print({k:len(v["rows"]) for k,v in docs.items()},flush=True);return
    conclusion=dict(protocol=_hash(PLAN),exam_rows=n,complete=n==24,matched_omitted=direct_only,
                    source={k:_hash(files[k]) for k in keys})
    pairs=[("ordinary","full"),("ordinary","direct"),("ordinary","matched"),
           ("full","direct"),("full","matched"),("matched","direct")]
    pairs=[(u,v) for u,v in pairs if u in keys and v in keys]
    for label, keep in (("all",lambda c:True),("strict",lambda c:c["id"] not in d["strict_overlap"])):
        ix=[i for i,c in enumerate(expected[:n]) if keep(c)]; subset=[expected[i] for i in ix]
        if not ix:
            continue
        args={k:[docs[k]["rows"][i] for i in ix] for k in keys}
        scores={k:[r["score"]["learner"] for r in g] for k,g in args.items()}
        totals={k:sum(v) for k,v in scores.items()}
        excess=totals["full"]-totals["ordinary"]
        conclusion[label]=dict(metrics={k:summarize(subset,g) for k,g in args.items()},
            contrasts={f"{v}-vs-{u}":dict(change=paired_delta([b-a for a,b in zip(scores[u],scores[v],strict=True)]),
                    same_incoming=matched_subset(args[u],args[v])) for u,v in pairs},
            fraction_of_full_excess_remaining={k:(totals[k]-totals["ordinary"])/excess if excess>0 else None for k in subset_groups},
            per_point=[dict(id=c["id"],score={k:scores[k][i] for k in keys}) for i,c in enumerate(subset)])
    _write(ROOT/"direct-only.json" if direct_only else REPORT,conclusion)
    print("TT144",n,{label:{k:v["own"] for k,v in conclusion[label]["metrics"].items()}
         for label in ("all","strict") if label in conclusion},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","run","report"))
    p.add_argument("--feeds",type=Path,default=Path("/tmp/tt25-rallies.json"))
    p.add_argument("--direct-only",action="store_true")
    p.set_defaults(n=24,cap=240,deck="assessment")
    a=p.parse_args()
    if a.mode=="run":
        a.mode="frozen";run(a)
    elif a.mode=="report":
        report(direct_only=a.direct_only)
    else:
        seal()
