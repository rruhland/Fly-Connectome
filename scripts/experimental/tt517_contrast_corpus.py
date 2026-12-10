"""Harvest physical same-receipt signed contrasts without opening the simulator."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import ceil
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt_rally_credit import rally_outcomes

ART=Path("artifacts")
ROOT=ART/"tt517_physical_contrasts"
OUT=ROOT/"corpus.json.gz"
DIR={490:"tt490_deep_reward",493:"tt493_handoff_window",498:"tt498_public_action_model",
     501:"tt501_early_equilibrium",502:"tt502_joint_choices",505:"tt505_earned_prefix",
     508:"tt508_received_choice"}
PROGRAM={490:"tt490_deep_reward",493:"tt493_handoff_window",498:"tt498_physical_course",
         501:"tt501_early_equilibrium",502:"tt502_joint_choices",505:"tt505_earned_prefix",
         508:"tt508_received_choice"}
SUFFIX={490:"receive_residual",493:"receive_residual",498:"receive_residual",
        501:"early_shared_finisher",505:"early_shared_finisher",
        502:"distinct_receive_laws",508:"distinct_receive_laws"}
MIN_CURRENT=.025


@lru_cache(maxsize=None)
def load(file):
    return _read(Path(file))


def source(study,name):
    return str(ART/DIR[study]/name)


def get_record(row):
    return row.get("row",row.get("result",row))["record"]


def dict_records(path):
    return {str(x["key"]):get_record(x) for x in load(path)["rows"]}


def launch_digest(shot):
    return digest_json({k:v for k,v in shot.items() if k!="id"})


def groups(study):
    if study in (490,493,498,501,505):
        if study==490:
            doc=load(source(study,"protocol.json"))
            for stage in ("p1","p2"):
                base,branches=[source(study,f"{stage}-{f}.json.gz") for f in ("native","actual")]
                cuts=source(study,f"{stage}-cut.json")
                for c in load(cuts)["cases"]:
                    yield full_group(study,c["id"],c["leg"],c["tick"],doc["rounds"][stage]["shots"][str(c["id"])],
                                     base,[branches],cuts,stage)
        elif study==493:
            doc=load(source(study,"protocol.json"))
            base,cuts=source(study,"direct-points.json.gz"),source(study,"scheduled-cues.json")
            for cue,file in (("early","early-trials.json.gz"),("observed","observed-trials.json.gz")):
                for c in load(cuts)["picks"]:
                    if c["cue"].get(cue):
                        yield full_group(study,c["id"],c["leg"],c["cue"][cue]["tick"],
                                         doc["rounds"]["practice"]["shots"][str(c["id"])],base,[source(study,file)],cuts,cue)
        elif study==498:
            doc=load(source(study,"physical-protocol.json"))
            cuts=source(study,"physical-cuts.json")
            for c in load(cuts)["picks"]:
                yield full_group(study,c["id"],c["leg"],c["cue"]["observed"]["tick"],
                                 doc["shots"][str(c["id"])],source(study,"native-practice.json.gz"),
                                 [source(study,"physical-alternatives.json.gz")],cuts,"observed")
        else:
            cuts=source(study,"actual-cuts.json" if study==501 else "protocol.json")
            doc=load(cuts)
            for row in doc["rows" if study==501 else "cases"]:
                c,k=row["origin"],row["cue"]
                if not k:
                    continue
                files=[source(study,"acquired.json.gz")] if study==501 else [
                    source(study,x+"-prefix.json.gz") for x in ("cheap","search")]
                yield full_group(study,c["id"],c["leg"],k["tick"],c["shot"],
                                 source(501,"reissue.json.gz"),files,cuts,"early")
    elif study==502:
        specs={z["id"]:z for z in load(source(study,"protocol.json"))["practice"]}
        tape=source(study,"practice.json")
        for g in load(tape)["rows"]:
            i,c=g["id"],g["case"]
            f=specs[i]["source"];b=load(f)
            if c["tick"]>=len(b["public"]):
                raise ValueError("No archived public cut")
            yield (i,c["index"]-1,c["tick"],b["shot"],b,
                   [(k,dict(o,actions=o["actions"]),tape) for k,o in g["result"].items()],
                   f,"snapshot",g,c)
    elif study==508:
        specs={z["id"]:z for z in load(source(study,"protocol.json"))["practice"]}
        for file in sorted((ART/DIR[study]/"branches").glob("*.json")):
            f=str(file)
            for g in load(f)["rows"]:
                i,c=g["id"],g["case"]
                b=load(specs[i]["source"])["points"][0]
                args=[(str(k),dict(o,actions=o["signed"]),f) for k,o in enumerate(g["branches"])]
                yield i,c["index"],g["tick"],b["shot"],b,args,specs[i]["source"],"partial_snapshot",g,c


def full_group(study,i,leg,t,shot,base,branches,cuts,phase):
    record=dict_records(base)[str(i)]
    choices=[("off",record,base)]
    for file in branches:
        for k,v in dict_records(file).items():
            if k.split("/")[0]==str(i):
                choices.append((f"{Path(file).stem}/{k.split('/')[-1]}",v,file))
    return i,leg,t,shot,record,choices,base,phase,None,cuts


def indexed_public(record,t):
    rows=record.get("public_demonstration",record.get("public",[]))
    if t<0 or t>=len(rows):
        return None
    cur=rows[t]
    if not isinstance(cur,dict) or cur["t"]!=t:
        raise ValueError("No unshifted public clock")
    return cur


def earned(row,leg):
    return rally_outcomes(row["events"])[leg]


def observed_outcome(events,score,offer,stop=None):
    """Post-action evaluator labels, never passed to the fitted input transform."""
    bounce=offer["near_bounce"]["time"]
    hit=next((e for e in events if e["time"]>=bounce and (stop is None or e["time"]<stop)
              and e["kind"]=="contact" and e.get("side")==1),None)
    leave=next((e for e in events if hit and e["time"]>=hit["time"] and (stop is None or e["time"]<stop)
                and e["kind"]=="separation" and e.get("collider")=="learner_racket"),None)
    return dict(paid=bool(score["legal"]),answered=bool(score["powered"]),
                winner=bool(score.get("won_on_return",score.get("winner",False))),
                touch=hit is not None,contact_clock=hit["time"]*60 if hit else None,
                native_departure_v=leave["velocity"] if leave else None)


def factual(record,reference,leg,cut,mode,enrolled=None):
    base_offer=reference["placements"]["delivered"][leg]
    tag=arrival(reference["events"],base_offer)
    if mode in ("snapshot","partial_snapshot"):
        # Existing experiment restores related native events/poses before branch and
        # records only post-cut events. Join an independently pinned common roll-in
        # for action comparisons. The original screens verified the full fingerprint.
        if enrolled["arrival"]!=tag:
            return None,"snapshot_arrival_hash"
        if mode=="partial_snapshot" and (not record["match"] or not record["received"]):
            return None,"partial_snapshot_unmatched"
        if record["legal"] is None or (mode=="snapshot" and not record["resolved"]):
            return None,"unresolved"
        start=base_offer["near_bounce"]["time"]
        replies=[e for e in record["events"] if e["kind"]=="legal_return" and e["time"]>=start]
        if start>cut/60+1e-8 and not any(e==base_offer["near_bounce"] for e in replies):
            return None,"snapshot_changed_legal_bounce"
        paid=next((k for k,e in enumerate(replies) if e["side"]==1),None)
        powered=paid is not None and any(e["side"]==-1 for e in replies[paid+1:])
        if (paid is not None)!=bool(record["legal"]) or powered!=record["powered"]:
            return None,"snapshot_referee_disagreement"
        future=next((e["time"] for e in record["events"]
                     if e["kind"]=="contact" and e.get("side")==-1
                     and e["time"]>base_offer["near_bounce"]["time"]),None)
        targets=observed_outcome(record["events"],record,base_offer,future)
        return (reference["actions"][:cut]+record["actions"],targets),None
    if len(record["placements"]["delivered"])<=leg:
        return None,"no_native_offer"
    offer=record["placements"]["delivered"][leg]
    if arrival(record["events"],offer)!=tag:
        return None,"changed_native_ball"
    if reference["actions"][:cut]!=record["actions"][:cut]:
        return None,"changed_declared_prefix"
    outcome=earned(record,leg)
    if outcome["reward"] is None:
        return None,"unresolved"
    j=record["placements"]["delivered"][leg+1:leg+2]
    targets=observed_outcome(record["events"],outcome,offer,j[0]["far_contact"]["time"] if j else None)
    return (record["actions"],targets),None


def harvest():
    ROOT.mkdir(exist_ok=True,parents=True)
    receipts,records,partial,denom,sources={},[],[],{},set()
    for study in DIR:
        sources.update((source(study,"protocol.json"),str(Path("scripts/experimental")/(PROGRAM[study]+".py"))))
        if study==498:
            sources.add(source(study,"physical-protocol.json"))
        cuts=Counter()
        for i,leg,t0,shot,base,choices,source0,mode,partial_row,enrolled in groups(study):
            cuts["assigned_receipts"]+=1
            cuts["assigned_branches"]+=len(choices)
            sources.add(source0)
            if isinstance(enrolled,str):sources.add(enrolled)
            oi=base["placements"]["delivered"][leg]
            inc=arrival(base["events"],oi)
            fp=launch_digest(shot)
            if inc not in receipts:
                receipts[inc]=dict(release=i,leg=leg,shot_fingerprint=fp, provenance=[])
            receipts[inc]["provenance"].append([study,mode,t0,source0])
            verified=[]
            for name,r,f in choices:
                sources.add(f)
                b,reason=factual(r,base,leg,t0,mode,enrolled)
                if b is None:
                    cuts[reason]+=1
                else:
                    cuts["certified_branches"]+=1
                    verified.append((name,r,f,*b))
            for (a,b) in combinations(verified,2):
                cuts["branch_pairs"]+=1
                n=min(len(a[3]),len(b[3]))
                tick=next((j for j in range(t0,n) if a[3][j]!=b[3][j]),None)
                if tick is None or a[3][:tick]!=b[3][:tick]:
                    cuts["unmatched_or_identical_commands"]+=1
                    continue
                if any(x[4]["contact_clock"] is not None and x[4]["contact_clock"]<=tick for x in (a,b)):
                    cuts["after_contact"]+=1
                    continue
                ua,ub=[np.asarray(x[3][tick],float) for x in (a,b)]
                if min(ua.size,ub.size)<5 or max(np.max(abs(ua)),np.max(abs(ub)))>.800001:
                    raise ValueError("Current option is not a finite legal actuator input")
                material=float(np.max(abs(ub-ua)))
                encounter=min([tick+12,n]+[ceil(x[4]["contact_clock"]) for x in (a,b)
                                           if x[4]["contact_clock"] is not None])
                later=sum(max(abs(x-y) for x,y in zip(u,v,strict=True))>=MIN_CURRENT
                          for u,v in zip(a[3][tick+1:encounter],b[3][tick+1:encounter],strict=True))
                p=dict(study=study,release=i,leg=leg,width=base["placements"]["card"]["exposure"],
                       aperture=mode,subsequent_law=SUFFIX[study],receipt=inc,shot_fingerprint=fp,cut=t0,tick=tick,
                       prefix=digest_json(a[3][:tick]),motion_floor=MIN_CURRENT,current_delta=material,
                       audit_only_later_material_clocks_before_touch=later,
                       audit_only_later_common_clocks_before_touch=max(0,encounter-tick-1),
                       stock_first=a[0] in ("off","original") or study==508 and int(a[0])==partial_row["rollin"],
                       stock_second=b[0]=="original" or study==508 and int(b[0])==partial_row["rollin"],
                       sides=[],public=None)
                for name,r,f,u,labels in (a,b):
                    h=indexed_public(r,tick+5)
                    p["sides"].append(dict(program=name,source=f,identity=digest_json(u),
                                           current_signed=u[tick],labels=labels,
                                           actual_q_after_5=h["q"] if h is not None else None))
                if mode=="partial_snapshot":
                    if tick==t0:
                        if [a[3][tick],b[3][tick]]!=partial_row["option_rates"]:
                            raise ValueError("TT508 first issued proposals differ from the registered public rates")
                        p["partial_public"]=partial_row["feature"]
                    cuts["only_partial_public"]+=1
                    partial.append(p)
                    continue
                clock_source=base if mode=="snapshot" else a[1]
                q0=indexed_public(clock_source,tick)
                q1=indexed_public(clock_source,tick-1)
                if q0 is None or q1 is None or q0["x"] is None:
                    cuts["no_usable_public"]+=1
                    continue
                if mode=="snapshot" and any(x[3][:tick]!=base["actions"][:tick] for x in (a,b)):
                    cuts["outside_available_snapshot_observer"]+=1
                    continue
                if mode!="snapshot":
                    J=[indexed_public(x[1],tick) for x in (a,b)]
                    prev=indexed_public(b[1],tick-1)
                    if (None in J or prev is None or prev["q"]!=q1["q"]
                            or any(j[k]!=q0[k] for j in J for k in ("x","q","ref"))):
                        cuts["unverified_current_body"]+=1
                        continue
                    ev0,ev1=([z for z in r[1]["events"] if z["time"]<=tick/60+1e-8] for r in (a,b))
                    if ev0!=ev1:
                        cuts["changed_native_prefix"]+=1
                        continue
                p["public"]=dict(x=q0["x"],q=q0["q"],ref=q0["ref"],q_last=q1["q"])
                cuts["verified_pairs"]+=1
                if material>=MIN_CURRENT:
                    cuts["material_current_pairs"]+=1
                records.append(p)
        denom[study]=dict(cuts)
    # Do not rerun or count repeated physical action/prefix pairs pooled from multiple analyses.
    unique={}
    for r in records+partial:
        k=(r["receipt"],r["prefix"],r["tick"],tuple(sorted(s["identity"] for s in r["sides"])))
        if k in unique:
            a,b=sorted((s["identity"],s["labels"]["paid"]) for s in unique[k]["sides"]),sorted(
                (s["identity"],s["labels"]["paid"]) for s in r["sides"])
            if a!=b:
                raise ValueError("Same physical action execution was assigned different legal labels")
        else:
            unique[k]=r
    p=dict(schema="tt517_same_receipt_current_signed_v1",included=denom,receipt_provenance=receipts,
           source_hashes={f:_hash(Path(f)) for f in sorted(sources)},pairs=list(unique.values()),
           deduplicated_pairs=len(records)+len(partial)-len(unique),
           method="Every candidate is an actually executed signed native command with an observed legal, "
                  "lost, or otherwise defined powered result. Physical future observations are labels only. "
                  "Provenance groups never enter models. Same physical time/canonical powered receipt, same "
                  "issued prefix through divergence, current public body/stereo confirmed or marked missing.")
    _write(OUT,p)
    print({k:v for k,v in denom.items()}, "unique",len(unique),"receipts",len(receipts),flush=True)
    return p


if __name__=="__main__":
    ArgumentParser(description=__doc__).parse_args()
    harvest()
