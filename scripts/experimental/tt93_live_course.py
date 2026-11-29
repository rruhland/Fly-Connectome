"""Prospective, paired continuous live credit on the exact TT93 wrist fixture."""
import argparse
from ast import literal_eval
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt93_wrist_games as game
from . import tt93_open_wrist_fixture as mount
from . import tt93_wrist_course as optical
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_curriculum import card,opening_candidates
from .tt37_opponent import draw
from .tt37_opponent_audit import CourtClearance
from .tt40_long_low import same_trace
from .tt4_transfer_trial import _hash,_read,_write

ROOT=mount.ROOT/"live"
PLAN=ROOT/"protocol.json"
SUMMARY=ROOT/"comparison.json"
PARITY=ROOT/"parity.json"
RESTORE=ROOT/"restore-audit.json"
FEEDS=optical.FEEDS
SEED=93062617
N=24
MODES=("stereo","fused")
mpc,school=optical.mpc,optical.school
goal_count=512
source_dir=Path(__file__).parent


def filename(tag):
    return ROOT/(tag+".json.gz")


def scope_inputs():
    carry=optical.season.CARRY
    return (FEEDS,mount.MODEL,mount.ROOT/"bore.json",optical.PLAN,optical.SCOUT,optical.HOLD,optical.REPORT,
            game.OUT,game.SUMMARY,carry,carry.with_suffix("").with_suffix(".npz"),mpc.BANK,
            mpc.BANK.with_suffix(".json"),optical.course.OPTIC,optical.course.PRACTICE,
            optical.course.PRACTICE.with_suffix(".json"),optical.season.fresh.RISK,
            source_dir/"tt38_joint_mpc.py",source_dir/"tt93_wrist_games.py",source_dir/"tt93_wrist_course.py",
            source_dir/"tt93_open_wrist_fixture.py",source_dir/"tt54_training_speedups.py")


def blocked_ids():
    prior=optical.mount.old_look.wrist
    original_stages=(prior.PLAN,optical.mount.old_look.PLAN,optical.PLAN,optical.SCOUT,optical.HOLD,game.OUT,
        mount.ROOT/"cone-pilot-partial-scouts.json.gz",optical.season.CARRY,
        mpc.BANK.with_suffix(".json"),optical.course.PRACTICE.with_suffix(".json"))
    busy=[Path("artifacts")/x for x in (
        "tt80_continuous_games/protocol.json",
        "tt84_installation_system/season.protocol.json",
        "tt84_installation_system/games.protocol.json",
        "tt90_installation_learning/protocol.json",
        "tt90_installation_learning/hard.protocol.json",
        "tt97_return_to_center/protocol.json",
        "tt99_protected_learning/protocol.json",
        "tt83_population_search/protocol.json",
        "tt75/protocol.json")]
    # A prior protocol alone need not imply sensory exposure. Distinguish
    # the unused 110-card TT93 source reservoir so it remains eligible if
    # its native scout, camera and game branches were never opened.
    chosen=set()
    busy_docs={}
    for f in (*original_stages,*busy):
        if not f.exists():
            continue
        d=_read(f)
        if f==optical.PLAN:
            continue
        chosen.update(x for x in prior.ids(d))
        if f in busy:
            busy_docs[str(f)]=_hash(f)
    return chosen,busy_docs


def targets(c,n=goal_count):
    return [list(draw(c,i,"random",None)[0]) for i in range(n)]


def freeze():
    if PLAN.exists():
        design()
        return
    _=optical.guaranteed()
    witness=_read(game.OUT)
    if not witness["complete"] or not _read(optical.REPORT)["admit_prospective_fusion"]:
        raise ValueError("Missing physical and optical build custody")
    held,reservations=blocked_ids()
    shots=mpc.measured_launches(FEEDS)
    admissible=sorted({int(r["id"]) for r in opening_candidates(shots)}-held)
    if len(admissible)<N:
        raise ValueError(f"Only {len(admissible)} unused measured launches available")
    rng=np.random.default_rng(SEED)
    # No practice ceiling, neutral run, delivery stratification, early
    # reject, grip trial, or result-dependent card selection.
    order=rng.permutation(admissible)[:N].tolist()
    rows=[]
    for i,num in enumerate(order):
        c=dict(card(int(num),"full",i,int(rng.integers(1,2**30))),
               profile="reach",opening="random",reply_seed=int(rng.integers(1,2**30)))
        rows.append(dict(card=c,shot=shots[num],goals=digest_json(targets(c)),
                         arm_order=list(MODES if i%2==0 else MODES[::-1])))
    ROOT.mkdir(exist_ok=True,parents=True)
    d=dict(schema="tt93-live-matched-open-wrist-1",source={str(k):_hash(k) for k in scope_inputs()},
           reserved_schedules=reservations,fixture_sha256=_hash(mount.MODEL),home=_read(optical.PLAN)["home"],
           withheld=sorted(held),admissible_count=len(admissible),cards=rows,goal_prefix=goal_count,
           qualification=100,arms=MODES,policy="Ordinary external RGB controller vs same full physical rig and live direct-joint policy with the frozen 62% calibrated TT93 wrist bearing correction. Both persist only earned RGB/encoder/rated-action fragments from their own actual returns. Same initial carry, complete unfiltered measured launches in random order, exact same independent TT37 target sequence for each matched pair. Whole bounds and behavior after any 100 milestone maintained. No timing/renderer regime change, dense optical optimization, canted geometry, or adaptive sensor model.")
    _write(PLAN,d)
    print("TT93 live roster",len(admissible),order,flush=True)


def design():
    d=_read(PLAN)
    if any(_hash(Path(f))!=sig for f,sig in d["source"].items()):
        raise ValueError("Frozen learner, optics, physical fixture or qualification data changed")
    ids={r["card"]["id"] for r in d["cards"]}
    if ids & set(d["withheld"]) or len(ids)!=len(d["cards"]) or len(ids)!=N:
        raise ValueError("Chromatic or motor practice release leaked into full-game course")
    return d


def border(ctl,tag):
    r=dict(plan_sha256=_hash(PLAN),tag=tag,rows=[],complete=False)
    output=filename(tag)
    if not output.exists():
        return r
    p=_read(output)
    if p["plan_sha256"]!=r["plan_sha256"] or p["tag"]!=tag:
        raise ValueError("Cannot combine memories from different schedules")
    expert_serial=ctl.serial
    if p["rows"]:
        document=dict(p,rows=[None]*expert_serial+p["rows"])
        optical.course.resume(ctl,ROOT/p["checkpoint"],document)
    return p


def bank_digest(path):
    h=sha256()
    with np.load(path,allow_pickle=False) as data:
        n=len(data["states"])
        for a,b,c in zip(data["states"],data["goals"],data["tags"],strict=True):
            h.update(np.asarray(a,dtype="<f8").tobytes())
            h.update(np.asarray(b,dtype="<f8").tobytes())
            h.update(repr(literal_eval(c)).encode())
        return int(data["serial"]),dict(rows=n,state_sha256=h.hexdigest())


def custody(write=False):
    p=design()
    if not PARITY.exists() or _read(PARITY)["plan"]!=_hash(PLAN) or _read(PARITY)["frozen_source"]!=_hash(game.OUT):
        raise ValueError("Frozen physical parity custody changed")
    if any(digest_json(targets(c["card"]))!=c["goals"] for c in p["cards"]):
        raise ValueError("At least one complete assigned TT37 draw stream changed")
    initial=optical.season.CARRY.with_suffix("").with_suffix(".npz")
    serial,digest=bank_digest(initial)
    arms={}
    for name in MODES:
        path=filename(name)
        if not path.exists():continue
        arm=_read(path)
        if arm["plan_sha256"]!=_hash(PLAN) or arm["tag"]!=name or len(arm["rows"])>N:
            raise ValueError("Restored arm does not belong to the immutable schedule")
        parent=digest
        for i,r in enumerate(arm["rows"]):
            entry=p["cards"][i]
            if (r["assignment"]!=i or r["id"]!=entry["card"]["id"] or r["memory"]["before"]!=parent
                    or audit(r["events"],opening_side=1)!=r["score"]
                    or any(w["draw"]!="random" or w["target"]!=list(draw(entry["card"],j,"random",None)[0])
                           for j,w in enumerate(r["placements"]["requested"]))):
                raise ValueError("Changed native point, memory continuity, or assigned draw")
            parent=r["memory"]["after"]
        if arm["rows"]:
            f=ROOT/arm["checkpoint"]
            if _hash(f)!=arm["checkpoint_sha256"] or bank_digest(f)!=(serial+len(arm["rows"]),parent):
                raise ValueError("Restored checkpoint differs from the latest actual point boundary")
        arms[name]=dict(rows=len(arm["rows"]),audited=sum("cad" in r for r in arm["rows"]),point_stream_sha256=_hash(path),
                        checkpoint=arm.get("checkpoint"),checkpoint_sha256=arm.get("checkpoint_sha256"),last_memory=parent)
    out=dict(protocol=_hash(PLAN),parity=_hash(PARITY),fixture=_hash(mount.MODEL),checked_law_prefix=p["goal_prefix"],
             release_ids=[x["card"]["id"] for x in p["cards"]],arms=arms)
    if write:
        if RESTORE.exists() and _read(RESTORE)!=out:raise ValueError("Do not overwrite the earlier archived restoration boundary")
        _write(RESTORE,out)
    return out


def append(ctl,doc,row):
    old=doc.get("checkpoint")
    count=len(doc["rows"])+1
    tag=doc["tag"]
    path=ROOT/f"{tag}-step-{count:02}.npz"
    h=optical.course.save(ctl,path)
    doc["rows"].append(row)
    doc.update(checkpoint=path.name,checkpoint_sha256=h,complete=count==N)
    _write(filename(tag),doc)
    # Preserve a recoverable old bank until the receipt update became atomic.
    if old and int(Path(old).stem.rsplit("-",1)[-1])%6:
        (ROOT/old).unlink(missing_ok=True)


def parity():
    """Two real short archive points prove defaults preserve the qualified TT93 behavior."""
    d=design()
    _,mounting=optical.guaranteed()
    src=next(r for r in _read(game.OUT)["rows"] if r["card"]["id"]==7715)
    home,raw,rank,cp=optical.act_setup()
    rows={}
    with mount.builder(mounting),mpc.centered(home),school.enabled():
        a=mpc.arena();res=mpc.resources(a)
        try:
            for mode in MODES:
                ctl=optical.actor_for(raw,rank,cp,{src["card"]["id"]})
                try:
                    old=src["arms"]["same-installation-wrist-fusion" if mode=="fused" else "same-installation-stereo"]
                    got=game.play(a,res,ctl,home,src,mode=="fused")
                    exact=all(digest_json(got[n])==digest_json(old[n]) for n in ("actions","events","placements","corrections"))
                    if not exact:
                        raise ValueError(f"Game mechanics/frozen optics parity failed in {mode}")
                    rows[mode]=dict(action_sha256=digest_json(got["actions"]),score=got["score"]["learner"],
                                    frames=len(got["actions"]),exact=exact)
                finally:ctl.close()
        finally:res[0].close();a.close()
    _write(PARITY,dict(frozen_source=_hash(game.OUT),plan=_hash(PLAN),release=src["card"]["id"],arms=rows))
    print("TT93 default parity",[(k,r["score"],r["frames"]) for k,r in rows.items()],flush=True)


def proof_summary(proof,guard,entry,row,prefix):
    actual=game.verify(proof,guard,entry,row)
    legal=audit(row["events"],opening_side=1)
    requests=row["placements"]["requested"]
    if (legal!=row["score"] or any(req["target"]!=goal for req,goal in zip(requests,targets(entry["card"],len(requests)),strict=True))
            or digest_json(targets(entry["card"]))!=entry["goals"]):
        raise ValueError("Native tally or full opponent stream differs")
    if prefix and legal["learner"]<100:
        raise ValueError("An ordinary replay did not reach one hundred legal arm returns")
    return actual


def hundred_receipt(tag,item,on):
    def keep(tree):
        path=ROOT/f"hundred-{tag}-{item['card']['id']}-prefix.json.gz"
        _write(path,dict(tag=tag,entry=item,body_sha256=_hash(mount.MODEL),live_trace=tree,
                         independent_replay_pending=True,preassigned_index=on))
    return keep


def verified_fast():
    from . import tt93_clearance_parity as accel
    q=_read(accel.OUT)
    if (q["protocol"]!=_hash(PLAN) or q["accelerator"]!=accel.signature() or q["fixture"]!=_hash(mount.MODEL)
            or len(q["comparisons"])<7 or not all(r["same_full_receipt"] for r in q["comparisons"])):
        raise ValueError("Accelerated clearance lacks exact archived parity")
    return accel


def global_nearest():
    from . import tt93_minimum_parity as tested
    q=_read(tested.OUT)
    if (q["protocol"]!=_hash(PLAN) or q["fixture"]!=_hash(mount.MODEL) or q["source"]!=tested.signature()
            or not q["full"] or len(q["comparisons"])<7 or q["new_cpu_s"]>=q["legacy_cpu_s"]):
        raise ValueError("Minimum acceleration lacks complete signed-distance parity or a measured speed gain")
    return tested.NearestCourt


def run(strategy="legacy",n=N):
    p=design()
    if not PARITY.exists() or _read(PARITY)["plan"]!=_hash(PLAN):
        raise ValueError("Reproduce actual qualified optics and command tapes before continuing live")
    _,mounting=optical.guaranteed()
    home,raw,rank,cp=optical.act_setup()
    chosen={r["card"]["id"] for r in p["cards"]}
    if not 1<=n<=N:raise ValueError("Choose a real prefix of the fixed 24-point course")
    custody()
    accel=verified_fast() if strategy=="fast" else None
    minimum=global_nearest() if strategy=="minimum" else None
    with mount.builder(mounting),mpc.centered(home),school.enabled():
        a=mpc.arena();proof=mpc.arena(width=64,height=48) if strategy!="defer" else None
        cad=mpc.arena(width=64,height=48,detail="cad") if proof is not None else None
        res=mpc.resources(a)
        guard=(accel.BoxCourt(cad.model) if accel is not None else minimum(cad.model) if minimum else
               CourtClearance(cad.model,articulated=True)) if cad else None
        actor={tag:optical.actor_for(raw,rank,cp,chosen) for tag in MODES}
        doc={tag:border(actor[tag],tag) for tag in MODES}
        try:
            for j,item in enumerate(p["cards"][:n]):
                for tag in item["arm_order"]:
                    ctx=doc[tag]; ctl=actor[tag]
                    if len(ctx["rows"])>j:continue
                    if len(ctx["rows"])!=j:
                        raise ValueError("Memory did not carry through every assigned earlier point")
                    print("TT93 live start",j+1,tag,item["card"]["id"],ctl.priors.digest(),flush=True)
                    r=game.play(a,res,ctl,home,item,tag=="fused",live=True,progress=12,
                                on_hundred=hundred_receipt(tag,item,j))
                    if proof is not None:
                        started=process_time()
                        if accel is None:r["cad"]=proof_summary(proof,guard,item,r,False)
                        else:
                            with patch.object(mount,"Clear",accel.BoxModule):
                                r["cad"]=proof_summary(proof,guard,item,r,False)
                        r["cad_cpu_s"]=process_time()-started
                    else:r["cad_pending"]=True
                    r["id"]=item["card"]["id"];r["assignment"]=j;append(ctl,ctx,r)
                    print("TT93 live done",j+1,tag,r["id"],r["score"]["learner"],
                          r["complete_point"],r["planner"].get("updates",0),len(r["corrections"]),
                          r["cad"]["global_cad"]["penetration_samples"] if "cad" in r else "CAD pending",flush=True)
        finally:
            for c in actor.values():c.close()
            res[0].close()
            if proof is not None:proof.close();cad.close()
            a.close()


def replay_pending(strategy="legacy"):
    d=design();_,mounting=optical.guaranteed();custody()
    accel=verified_fast() if strategy=="fast" else None
    minimum=global_nearest() if strategy=="minimum" else None
    conditional=strategy=="auto"
    if conditional:
        from . import tt93_minimum_parity as tested
    evidence=[]
    with mount.builder(mounting),mpc.centered(d["home"]),school.enabled(cameras=False):
        proof=mpc.arena(width=64,height=48);cad=mpc.arena(width=64,height=48,detail="cad")
        standard=CourtClearance(cad.model,articulated=True)
        guard=accel.BoxCourt(cad.model) if accel is not None else minimum(cad.model) if minimum else standard
        measure=tested.Compare(cad.model) if conditional else None
        try:
            docs={k:_read(filename(k)) for k in MODES}
            for i,entry in enumerate(d["cards"]):
                for tag in entry["arm_order"]:
                    doc=docs[tag]
                    if i>=len(doc["rows"]):continue
                    r=doc["rows"][i]
                    if "cad" in r:continue
                    t=process_time()
                    if measure is not None:
                        try:
                            r["cad"]=proof_summary(proof,measure,entry,r,False)
                        except tested.ReplayParityMismatch:
                            r["cad"]=proof_summary(proof,standard,entry,r,False)
                            r["cad_method"]="legacy"
                            _write(ROOT/"minimum-cad-auto.json",dict(case=r["id"],qualified=False,reason="Different signed minimum"))
                            measure=None
                        else:
                            r["cad_method"]="legacy and exact-min compared"
                            evidence.append(dict(tag=tag,id=r["id"],samples=r["cad"]["global_cad"]["samples"]))
                            ready=len(evidence)>=7 and measure.n>=18000
                            pays=measure.new_cpu<.82*measure.legacy_cpu
                            if ready or (measure.n>=3000 and not pays):
                                q=dict(protocol=_hash(PLAN),fixture=_hash(mount.MODEL),source=tested.signature(),
                                       full=ready,qualified=bool(ready and pays),comparisons=evidence,checked_samples=measure.n,
                                       legacy_cpu_s=measure.legacy_cpu,new_cpu_s=measure.new_cpu,
                                       original_narrow_calls=measure.fast.unpruned,new_narrow_calls=measure.fast.tested)
                                _write(ROOT/"minimum-cad-auto.json",q)
                                if ready and pays:
                                    _write(tested.OUT,q)
                                    minimum=global_nearest()
                                    guard=minimum(cad.model)
                                measure=None
                    elif accel is None:
                        r["cad"]=proof_summary(proof,guard,entry,r,False)
                        r["cad_method"]="continuous exact minimum" if minimum else "legacy"
                    else:
                        with patch.object(mount,"Clear",accel.BoxModule):
                            r["cad"]=proof_summary(proof,guard,entry,r,False)
                        r["cad_method"]="inflated AABB"
                    r["cad_cpu_s"]=process_time()-t;r.pop("cad_pending",None)
                    _write(filename(tag),doc)
                    print("TT93 independent proof",tag,i+1,r["id"],r["cad"]["global_cad"]["samples"],flush=True)
        finally:proof.close();cad.close()


def inspect_hundred():
    """Re-run every recorded 100 prefix with renderer-free native TT37 and full CAD."""
    p=design();_,mounting=optical.guaranteed()
    todo=list(ROOT.glob("hundred-*-prefix.json.gz"))
    if not todo:return
    with mount.builder(mounting),mpc.centered(p["home"]),school.enabled(cameras=False):
        a=mpc.arena(width=64,height=48);c=mpc.arena(width=64,height=48,detail="cad")
        guard=CourtClearance(c.model,articulated=True)
        try:
            for f in sorted(todo):
                w=_read(f); row=w["live_trace"]; item=w["entry"]
                if p["cards"][w["preassigned_index"]]!=item or w["body_sha256"]!=_hash(mount.MODEL):
                    raise ValueError("Not an ordinary preassigned current-fixture witness")
                audited=proof_summary(a,guard,item,row,True)
                positive=audited["global_cad"]["penetration_samples"]==0 and not audited["local_module_penetrations"]
                out=f.with_name(f.name.replace("-prefix.json.gz","-witness.json"))
                _write(out,dict(assigned_id=item["card"]["id"],tag=w["tag"],score=row["score"],
                     prefix_sha256=_hash(f),fixture_sha256=_hash(mount.MODEL),exact_event_sha256=digest_json(row["events"]),
                     safe=positive,cad=audited,receipt="Renderer-free independent native physics replay. Counting only the ordinary referee's legal physical near returns within this continuous unmodified opponent point."))
                if not positive:raise ValueError(f"100 prefix did not independently clear CAD {out}")
        finally:a.close();c.close()


def peak():
    p=design(); summary=_read(SUMMARY)
    if summary["plan_sha256"]!=_hash(PLAN) or not summary["complete"]:
        raise ValueError("Require all scored points and all independent proof receipts before sealing the peak")
    tapes={k:_read(filename(k)) for k in MODES}
    i=max(range(N),key=lambda j:tapes["fused"]["rows"][j]["score"]["learner"])
    entry=p["cards"][i];direct=tapes["fused"]["rows"][i];control=tapes["stereo"]["rows"][i]
    if (audit(direct["events"],opening_side=1)!=direct["score"] or direct["cad"]["global_cad"]["penetration_samples"]
            or direct["cad"]["local_module_penetrations"]):
        raise ValueError("The highest fused point did not independently verify")
    value=dict(body="TT93 changed open-wrist fixture only, not the original centered arm benchmark",
               fixture_sha256=_hash(mount.MODEL),plan_sha256=_hash(PLAN),peak_index=i,entry=entry,home=p["home"],
               tape_hashes={k:_hash(filename(k)) for k in MODES},paired_same_rig=index_pair(control,direct),
               fused=direct,stereo=control)
    _write(ROOT/"peak-witness.json.gz",value)
    print("TT93 exact peak",entry["card"]["id"],direct["score"]["learner"],len(direct["placements"]["requested"]),flush=True)


def summarize():
    p=design()
    existing={f:_read(filename(f)) if filename(f).exists() else dict(rows=[]) for f in MODES}
    count=min(len(r["rows"]) for r in existing.values()); rows=[]
    actual={k:Counter() for k in MODES}
    matched=Counter()
    for i,r in enumerate(p["cards"][:count]):
        before,after=(existing[k]["rows"][i] for k in MODES)
        cad=[s.get("cad") for s in (before,after)]
        summary=dict(id=r["card"]["id"],paired=index_pair(before,after),
                     terminal=[before["complete_point"],after["complete_point"]],
                     updates=[int(s["planner"].get("updates",0)) for s in (before,after)],
                     fragments=[int(s["planner"].get("credited_fragments",0)) for s in (before,after)],
                     wrist=len(after["corrections"]),
                     cad=[s["global_cad"]["samples"] if s else None for s in cad],
                     global_penetrations=[s["global_cad"]["penetration_samples"] if s else None for s in cad],
                     local_penetrations=[len(s["local_module_penetrations"]) if s else None for s in cad])
        rows.append(summary)
        for key,a in zip(MODES,(before,after),strict=True):
            for o in a["placements"]["delivered"]:
                group=lane(o)
                actual[key][group]+=1
                actual[key][group+"_returned"]+=bool(o["near_landed"])
        for o in summary["paired"]["matched_offers"]:
            group=o["lane"]
            matched[group]+=1;matched[group+"_stereo"]+=bool(o["stock"]);matched[group+"_fused"]+=bool(o["fused"])
            matched[group+"_stereo_only"]+=bool(o["stock"] and not o["fused"])
            matched[group+"_fused_only"]+=bool(o["fused"] and not o["stock"])
    paired=np.array([r["paired"]["scores"] for r in rows],dtype=int).reshape(-1,2)
    update=np.array([r["updates"] for r in rows],dtype=int).reshape(-1,2)
    verified=sum(all(v is not None for v in r["cad"]) for r in rows)
    data=dict(plan_sha256=_hash(PLAN),complete=count==N and verified==N,scored_complete=count==N,
              closed_pairs=count,verified_pairs=verified,rows=rows,aggregate={},
              all_physical_deliveries={f:dict(v) for f,v in actual.items()},matched_by_lane=dict(matched))
    if count:
        same=np.array([r["paired"]["equal_boundary_bank"] for r in rows],dtype=bool)
        data["aggregate"]=dict(total=paired.sum(axis=0).tolist(),max=paired.max(axis=0).tolist(),
            median=np.median(paired,axis=0).tolist(),learning_updates=update.sum(axis=0).tolist(),
            learning_fragments=np.sum([r["fragments"] for r in rows],axis=0).tolist(),
            fused_better=int(np.sum(paired[:,1]>paired[:,0])),fused_worse=int(np.sum(paired[:,1]<paired[:,0])),
            equal_entry_bank=dict(points=int(same.sum()),scores=paired[same].sum(axis=0).tolist()),
            at_least={str(j):np.sum(paired>=j,axis=0).tolist() for j in (1,5,10,25,60,100)})
    _write(SUMMARY,data)
    print("TT93 paired live",count,data["aggregate"],flush=True)


def lane(o):
    line=o.get("receive_line")
    if not line:
        return "no_line"
    x,z,*_=optical.old_look.central.deep(np.r_[line["xyz"],line["velocity"]])
    return ("central_low" if abs(x)<.10 else "wing_low") if z<1.00 else "ordinary"


def index_pair(old,new):
    t=[]
    changed=next((i for i,(u,v) in enumerate(zip(old["actions"],new["actions"])) if u!=v),None)
    if changed is None and old["actions"]!=new["actions"]:
        changed=min(len(old["actions"]),len(new["actions"]))
    proof_time=float("inf") if changed is None else changed*mpc.DT+1e-8
    pre=[e for e in old["events"] if e["time"]<=proof_time]
    if digest_json(pre)!=digest_json([e for e in new["events"] if e["time"]<=proof_time]):
        raise ValueError("Native event histories diverged before a changed issued command")
    wrist=min((c["tick"] for c in new["corrections"]),default=None)
    bank_same=old["memory"]["before"]==new["memory"]["before"]
    if bank_same and changed is not None and (wrist is None or changed<wrist):
        raise ValueError("Controllers with the same bank changed command before the additional sensor cue")
    for i,(a,b) in enumerate(zip(old["placements"]["delivered"],new["placements"]["delivered"])):
        if all(same_trace(a[n],b[n]) for n in ("far_contact","near_bounce")):
            j=a["far_contact"]["step"]
            stop=lambda o,r:o["near_contact"]["step"] if o.get("near_contact") else r["events"][-1]["step"]
            sa,sb=stop(a,old),stop(b,new)
            credited=sum(j<=c["tick"]<sb for c in new["corrections"])
            saturation=[sum(any(abs(u)>=.799999 for u in command[:5]) for command in d["actions"][j:k])
                        for d,k in ((old,sa),(new,sb))]
            t.append(dict(leg=i,lane=lane(a),stock=a["near_landed"],fused=b["near_landed"],
                          wrist_corrected_clocks_before_contact=credited,
                          rated_rate_bound_clocks=saturation))
    return dict(scores=[x["score"]["learner"] for x in (old,new)],matched_offers=t,
                equal_boundary_bank=bank_same,
                first_action_difference=changed,own_before_first_action_difference=audit(pre,opening_side=1)["learner"],
                first_wrist_correction=wrist)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("mode",choices=("plan","parity","custody","run","audit","summary","hundred","peak"))
    q.add_argument("--n",type=int,default=N)
    q.add_argument("--cad",choices=("legacy","fast","minimum","auto","defer"),default="legacy")
    a=q.parse_args()
    if a.mode=="run" and a.cad=="auto":q.error("Automatic parity is for the independent audit of saved tapes")
    {"plan":freeze,"parity":parity,"custody":lambda:print(custody(write=True)),
     "run":lambda:run(a.cad,a.n),"audit":lambda:replay_pending(a.cad),"summary":summarize,
     "hundred":inspect_hundred,"peak":peak}[a.mode]()
