"""Learn on real capped three-return drills, with equal completed receive exposure."""
import argparse
from ast import literal_eval
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch

import numpy as np

from . import tt143_carry_the_teacher as history
from . import tt157_retained_corrections as early
from . import tt180_retained_rally_skill as late
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt39_rally_witness import witness
from .tt109_course_gzip import CourseGzip
from .tt111_course_report import paired_delta, summarize, validate
from .tt120_native_continuation import ContinuePlayer
from .tt150_paid_center import category,project
from .tt165_rally_age import effects
from .tt80_course_report import matched_subset

ROOT=Path("artifacts/tt189_short_exposure")
PLAN=ROOT/"protocol.json"
PRACTICE=ROOT/"drills.json.gz"
STANDARD=history.ROOT/"teacher.json.gz"
BOUNDARIES=(70,294)
SEED=189301477
course,season=history.learner.course,history.learner.season
mpc=course.mpc
VERIFIERS={
    70: (early.PLAN,early.BASE,early.ROOT/"ordinary12.json.gz"),
    294: (late.PLAN,late.ROOT/"before.json.gz",late.ROOT/"after.json.gz"),
}


def weights(file):
    return file.with_suffix("").with_suffix(".npz")


def boundary(n):
    return ROOT/f"dose-{n}.json.gz"


def exam(n):
    return ROOT/f"exam-{n}.json.gz"


def received(row):
    deliveries=row["placements"]["delivered"]
    result=[v for v in deliveries if v.get("near_bounce")]
    paid=[bool(v.get("near_landed")) for v in result]
    if sum(paid)!=row["score"]["learner"] or not all(paid[:-1]):
        raise ValueError("Physical returns do not match completed legal-bounce receives")
    return result


def dynamic_cap(completed,target):
    if not 0<=completed<target<=BOUNDARIES[-1]:
        raise ValueError("Cap may not open another point after the boundary")
    return 2*min(3,target-completed)


def seal(feeds):
    ROOT.mkdir(exist_ok=True,parents=True)
    original=_read(STANDARD)
    source=_read(history.TRAINED)
    original_cards=_read(history.PLAN)["practice"]
    if original_cards!=original["cards"] or len(original["rows"])!=48 or len({c["id"] for c in original_cards})!=48:
        raise ValueError("Need all 48 original full ordinary training points in order")
    if original["carry_sha256"]!=_hash(history.TRAINED) or source["checkpoint_sha256"]!=_hash(weights(history.TRAINED)):
        raise ValueError("The calibrated original starting bank changed")
    expected=source["rows"][-1]["memory"]["after"]
    for c,r in zip(original_cards,original["rows"],strict=True):
        validate(c,r)
        if expected!=r["memory"]["before"] or r["events"][-1]["kind"]!="point":
            raise ValueError("The historical control did not carry through natural whole points")
        expected=r["memory"]["after"]
    doses={}
    for index,n in zip((12,48),BOUNDARIES,strict=True):
        rows=original["rows"][:index]
        paid=sum(r["score"]["learner"] for r in rows)
        offered=sum(len(received(r)) for r in rows)
        if offered!=n:
            raise ValueError("Archived matched exposure differs")
        doses[str(n)]=dict(historical_games=index,offered=offered,paid=paid,missed=offered-paid)
    fields={}
    shot=mpc.measured_launches(feeds)
    fp=lambda c:tuple(v for k,v in sorted(shot[c["id"]].items()) if k!="id")
    pract_ids={c["id"] for c in original_cards}
    pract_shots={fp(c) for c in original_cards}
    if len(pract_shots)!=48:
        raise ValueError("Duplicate measured practice launch")
    files=[history.PLAN,history.TRAINED,weights(history.TRAINED),STANDARD,weights(STANDARD),feeds,
           mpc.BANK,mpc.BANK.with_suffix(".json"),course.OPTIC,course.PRACTICE,season.fresh.RISK,
           early.CASES["ordinary12"],weights(early.CASES["ordinary12"])]
    for n,(ref,before,after) in VERIFIERS.items():
        cards=_read(ref)["assessment"]
        for f in (before,after):
            d=_read(f)
            if d["cards"]!=cards or len(d["rows"])!=len(cards):
                raise ValueError("Changed established full-point exam")
        ids={c["id"] for c in cards}
        shapes={fp(c) for c in cards}
        if len(ids)!=len(cards) or len(shapes)!=len(cards) or ids&pract_ids or shapes&pract_shots:
            raise ValueError("The practice releases and this exam are not disjoint")
        fields[f"exam{n}"]=cards
        files.extend((ref,before,after))
    if ({c["id"] for c in fields["exam70"]}&{c["id"] for c in fields["exam294"]} or
        {fp(c) for c in fields["exam70"]}&{fp(c) for c in fields["exam294"]}):
        raise ValueError("Early development exam and later independent exam overlap")
    with np.load(weights(history.TRAINED)) as z:
        serial=int(z["serial"])
    rng=np.random.default_rng(SEED)
    cards=list(original_cards)
    used_seeds={c["seed"] for c in cards}
    used_replies={c["reply_seed"] for c in cards}
    def unseen(seen):
        u=int(rng.integers(1,2**30))
        while u in seen:
            u=int(rng.integers(1,2**30))
        seen.add(u)
        return u
    for cycle in range(15):
        for j in rng.permutation(48):
            original=original_cards[int(j)]
            cards.append(dict(history.learner.trial.card(original["id"],"full",len(cards),unseen(used_seeds)),
                              profile="reach",opening="random",reply_seed=unseen(used_replies)))
    d=dict(schema="tt189-native-short-rallies-at-equal-receives-v1",practice=cards,repeat_seed=SEED,
           first_serial=serial,doses=doses,input_sha256={str(p):_hash(p) for p in files},
           source_initial_digest=source["rows"][-1]["memory"]["after"],**fields,
           rule="One continuous carried ordinary real direct-joint learner from the exact original TT143.TRAINED bank. First 48 normal measured releases and broad continuous reactive TT37 draws in original chronological order, then immutable independent shuffled cycles over the same 48 release recordings. Train on games truncated up to six alternating paid returns, always immediately on a genuine own reward, never on a live inbound. Use twice the smaller of three or remaining completed receives until 70 and 294. Every unscored genuine legal-bounce delivery that terminates naturally is a completed attempt. No practice faults are fabricated, every actual natural miss and zero-launch result stays. Stock credit is performed before the cap. The two checkpoints are exact after 70 and 294 attempts and play all assigned ordinary full frozen games on their existing held exams. No promotion or early stopping due to scores, and capped drill points never count toward long-rally milestones.",
           record_rule="Use command-only native/CAD witness for genuine same-incoming rescues in each exam against its unrestricted matched-dose counterpart and any new 68-own or larger exam game. Report all capped training exposure separately.")
    if PLAN.exists() and _read(PLAN)!=d:
        raise ValueError("Changed sealed capped practice")
    _write(PLAN,d)
    print("sealed actual equal exposures",doses,"release counts",48,len(fields["exam70"]),len(fields["exam294"]),flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p["input_sha256"].items()):
        raise ValueError("Changed frozen practice/control input")
    return p


def interpret(row,cap):
    deliveries=received(row)
    s=row["score"]
    if s["returns"]>cap or s["learner"]>cap//2:
        raise ValueError("Executed beyond the short drill cap")
    e=row["events"][-1]
    ended=e["kind"]=="point"
    stopped=s["returns"]==cap and not ended
    if stopped:
        pulses=[i for i,p in enumerate(row["events"]) if p["kind"]=="legal_return"]
        last=row["events"][pulses[-1]] if pulses else {}
        trailing=row["events"][pulses[-1]+1:] if pulses else []
        if (last.get("side")!=1 or s["learner"]!=cap//2 or s["opponent"]!=s["learner"] or
            len(deliveries)!=s["learner"] or any(p["kind"] not in ("separation",) for p in trailing)):
            raise ValueError("Drill interrupted an incoming try instead of stopping on own credit")
        if row.get("actions") and last["step"]!=len(row["actions"]):
            raise ValueError("Drill continued past the last paid control clock")
    elif not ended:
        raise ValueError("An unresolved timer truncation is not an actual miss")
    if len(deliveries)>cap//2:
        raise ValueError("Too many completed receives")
    return dict(cap_alternations=cap,deliberate_stop=stopped,on_own_landing=stopped,
                physical_terminal=ended,offered=len(deliveries),paid=s["learner"],
                missed=len(deliveries)-s["learner"],terminal_reason=e.get("reason"))


class DoseReached(Exception):
    pass


def train(n,feeds):
    p=checked()
    if n==294 and not boundary(70).exists():
        raise ValueError("Keep the exact earlier matched checkpoint first")
    full=_read(PRACTICE) if PRACTICE.exists() else {"rows":[]}
    rows=full["rows"]
    done=sum(len(received(r)) for r in rows)
    if done>n and boundary(n).exists():
        return
    if done>n or any(r["drill"]["cumulative_attempts"]>n for r in rows):
        raise ValueError("Training lost the specified earlier boundary")
    orig=mpc.play
    controls=_read(STANDARD)["rows"]
    i=len(rows)
    first_clock=process_time()
    first_wall=monotonic()
    phase_file=ROOT/f"train-{n}.timing.json"
    previous_timing=_read(phase_file)["segments"] if phase_file.exists() else []
    if done<n:
        def play(*v,**kw):
            nonlocal done,i
            if done==n:
                raise DoseReached
            cap=dynamic_cap(done,n)
            start=monotonic()
            # caps affect only the original referee-loop exit, after reward.
            row=orig(*v[:13],cap,*v[14:],**kw)
            elapsed=monotonic()-start
            card=v[7]; validate(card,row)
            try:
                ledger=interpret(row,cap)
            except ValueError:
                _write(ROOT/"cap-receipt-diagnostic.json.gz",dict(card=card,index=i,cap=cap,row=row))
                raise
            done+=ledger["offered"]
            if done>n:
                raise ValueError("Drill crossed the matched dose")
            same=None
            if i<48 and row["memory"]["before"]==controls[i]["memory"]["before"]:
                source=controls[i]
                k=len(row["actions"])
                same=row["actions"]==source["actions"][:k]
                ep=[e for e in source["events"] if e["time"]<=k*mpc.DT+1.e-7]
                if not same or digest_json(row["events"])!=digest_json(ep):
                    _write(ROOT/"original-prefix-parity-failed.json.gz",dict(drill_index=i,cap=cap,card=card,actual=row,archive=source,
                           same_controls=same,events_prefix_count=len(ep),actual_events=len(row["events"]),
                           first_changed=next((i for i,(x,y) in enumerate(zip(row["actions"],source["actions"])) if x!=y),None)))
                    raise ValueError("An identical opening and identical bank did not reproduce the ordinary physical prefix")
            i+=1
            row["drill"]=dict(ledger,stage=n,practice_index=i,cumulative_attempts=done,
                              real_play_wall_s=elapsed,original_prefix_exact=same)
            print("short",i,card["id"],"own",ledger["paid"],"attempts",done,"of",n,
                  "cap" if ledger["deliberate_stop"] else "native-finish",flush=True)
            return row

        a=argparse.Namespace(feeds=feeds,mode="live",deck="practice",n=len(p["practice"]),
                            cap=6,resume=PRACTICE.exists())
        try:
            with patch.object(mpc,"play",play),patch.object(course,"_checkpoint_writer",lambda _a:CourseGzip()):
                history.learner.evaluate(a,history.TRAINED,PLAN,PRACTICE)
        except DoseReached:
            pass
        if done!=n:
            raise ValueError("The prespecified practice cards did not supply enough actual receives")
        previous_timing.append(dict(complete_points=i-len(rows),attempts=done-sum(len(received(r)) for r in rows),
                                 cpu_s=process_time()-first_clock,wall_s=monotonic()-first_wall))
        _write(phase_file,dict(boundary=n,segments=previous_timing))
        full=_read(PRACTICE)
    if len(full["rows"])<1 or full["rows"][-1]["drill"]["cumulative_attempts"]!=n:
        raise ValueError("Wrong target checkpoint")
    source=weights(PRACTICE)
    with np.load(source) as z:
        after_serial=int(z["serial"])
    if full["checkpoint_sha256"]!=_hash(source) or after_serial!=p["first_serial"]+len(full["rows"]):
        raise ValueError("Drill bank replaced or reset")
    out=boundary(n)
    target=weights(out)
    target.write_bytes(source.read_bytes())
    # Publish only physically completed receipt cards at this cloned boundary.
    _write(out,{**full,"cards":p["practice"][:len(full["rows"])],"dose":n,"serial":after_serial,
                "source_training_ledger":_hash(PRACTICE),"starting_digest":p["source_initial_digest"]})
    print("sealed acquired boundary",n,"games",len(full["rows"]),"serial",after_serial,"bank",_hash(target),flush=True)


def evaluate(n,feeds):
    p=checked()
    f=boundary(n)
    d=_read(f); path=exam(n)
    if d["dose"]!=n or _hash(weights(f))!=d["checkpoint_sha256"]:
        raise ValueError("Wrong exact practice dose bank")
    a=argparse.Namespace(feeds=feeds,mode="frozen",deck=f"exam{n}",n=len(p[f"exam{n}"]),
                        cap=240,resume=path.exists())
    factory=ContinuePlayer if n==294 else season.Player
    with patch.object(season,"Player",factory):
        history.learner.evaluate(a,f,PLAN,path)


def footprint(rows):
    notes=[]; kinds={}; ages={}; lanes={}
    for r in rows:
        for i,offer in enumerate(received(r)):
            line=offer.get("receive_line")
            name="unmeasured"
            lane="unmeasured"
            if line:
                if line["xyz"][1]>=-1.53 and line["velocity"][1]<0:
                    x,z=project(line)[:2]
                    name=category(x,z)
                    lane="left" if x<-.10 else "right" if x>.10 else "center"
                    notes.append([x,z])
            for table,k in ((kinds,name),(lanes,lane),(ages,str(i) if i<3 else "3+")):
                a=table.setdefault(k,[0,0])
                a[0]+=1
                a[1]+=bool(offer["near_landed"])
    def entries(table):
        return {k:dict(offered=counts[0],paid=counts[1]) for k,counts in sorted(table.items())}
    return dict(groups=entries(kinds),lateral=entries(lanes),after_own_returns=entries(ages),
                projected_x_z_quantiles=np.quantile(np.array(notes),[0,.1,.5,.9,1.],axis=0).tolist() if notes else None)


def training_summary(rows,drills):
    notes=[r["drill"] for r in rows] if drills else []
    actual_offers=sum(len(received(r)) for r in rows)
    paid=sum(r["score"]["learner"] for r in rows)
    return dict(points=len(rows),unique_releases=len({r["shot"]["id"] for r in rows}),
                repeat_starts=len(rows)-len({r["shot"]["id"] for r in rows}),offered=actual_offers,paid=paid,
                missed=actual_offers-paid,points_capped=sum(x["deliberate_stop"] for x in notes),
                shortened_boundary_cap=sum(x["cap_alternations"]<6 for x in notes),
                natural_ends=sum(r["events"][-1]["kind"]=="point" for r in rows),
                no_completed_receive=sum(not len(received(r)) for r in rows),
                new_fragments=sum(r["planner"].get("credited_fragments",0) for r in rows),
                coverage=footprint(rows),actual_controls=sum(len(r["actions"]) for r in rows),
                actor_cpu_s=sum(r["runtime_cpu_s"] for r in rows),
                gameplay_wall_s=sum(x["real_play_wall_s"] for x in notes) if notes else None)


def bank_lineage(doc,n,p):
    def origins(file):
        with np.load(file) as z:
            serials=[v[1] for v in map(literal_eval,z["tags"]) if v[0]=="live" and v[1]>p["first_serial"]]
            return len(z["tags"]),serials
    short=weights(boundary(n))
    long=weights(early.CASES["ordinary12"] if n==70 else STANDARD)
    total,gained=origins(short)
    base_total,base_gained=origins(long)
    if total!=768 or base_total!=768 or any(v>doc["serial"] for v in gained):
        raise ValueError("Wrong retained rows or training phase serial")
    return dict(weights=doc["checkpoint_sha256"],serial=doc["serial"],digest=doc["rows"][-1]["memory"]["after"],
                short=dict(starting_rows_left=total-len(gained),new_rows_left=len(gained),represented_new_points=len(set(gained))),
                full=dict(starting_rows_left=base_total-len(base_gained),new_rows_left=len(base_gained),represented_new_points=len(set(base_gained))))


def audit_drills(n,p):
    doc=_read(boundary(n)); rows=doc["rows"]
    if doc["dose"]!=n or doc["cards"]!=p["practice"][:len(rows)]:
        raise ValueError("Wrong short practice lineage")
    counts=0
    before=p["source_initial_digest"]
    for i,(c,r) in enumerate(zip(doc["cards"],rows,strict=True),1):
        validate(c,r)
        history=r["drill"]
        target=70 if counts<70 else 294
        cap=dynamic_cap(counts,target)
        if r["memory"]["before"]!=before or history["practice_index"]!=i:
            raise ValueError("Uninterrupted retained bank lineage differs")
        before=r["memory"]["after"]
        correct=interpret(r,cap)
        counts+=correct["offered"]
        if counts!=history["cumulative_attempts"] or any(history[k]!=v for k,v in correct.items()):
            raise ValueError("Capped dose differs from issued controls")
    if n!=counts or _hash(weights(boundary(n)))!=doc["checkpoint_sha256"]:
        raise ValueError("Wrong exposure or bank")
    return doc


def report(partial=False):
    p=checked(); orig=_read(STANDARD)
    result={}
    for n,group in VERIFIERS.items():
        if partial and not exam(n).exists():
            continue
        d=audit_drills(n,p)
        _,ref,ordinary=group
        cards=p[f"exam{n}"]
        paths={"start":ref,"long":ordinary,"short":exam(n)}
        exams={k:_read(f) for k,f in paths.items()}
        for name,g in exams.items():
            if g["cards"]!=cards or len(g["rows"])!=len(cards):
                raise ValueError("Incomplete full-point exam")
            bank=g["rows"][0]["memory"]["before"] if name!="short" else d["rows"][-1]["memory"]["after"]
            for c,r in zip(cards,g["rows"],strict=True):
                validate(c,r)
                if r["memory"]["before"]!=bank or r["memory"]["after"]!=bank:
                    raise ValueError("Frozen exam wrote motor credit")
        metrics={k:summarize(cards,g["rows"]) for k,g in exams.items()}
        all_pairs={}
        for x,y in (("start","long"),("start","short"),("long","short")):
            a,b=exams[x],exams[y]
            diffs=[v["score"]["learner"]-u["score"]["learner"] for u,v in zip(a["rows"],b["rows"],strict=True)]
            all_pairs[f"{x}->{y}"]=dict(delta=paired_delta(diffs),same=matched_subset(a["rows"],b["rows"]),
                                         depth=effects(a,b),release_diffs=diffs)
        result[str(n)]=dict(exams=metrics,pairs=all_pairs,bank=bank_lineage(d,n,p), train={"short":training_summary(d["rows"],True),
                "long":training_summary(orig["rows"][:p["doses"][str(n)]["historical_games"]],False)},
                short_training_process={str(x):_read(ROOT/f"train-{x}.timing.json") if (ROOT/f"train-{x}.timing.json").exists() else None
                                        for x in BOUNDARIES if x<=n},exam_paths={k:_hash(f) for k,f in paths.items()})
        print("TT189",n,"full frozen exams",[(k,z["own"]) for k,z in metrics.items()],flush=True)
    _write(ROOT/("early-results.json" if partial else "results.json"),dict(protocol=_hash(PLAN),doses=result))


def verify():
    p=checked()
    proofs={}
    for n, (_,before,long) in VERIFIERS.items():
        pex=exam(n); cards=p[f"exam{n}"]; current=_read(pex)
        others={"start":before,"long":long}
        r={k:_read(f)["rows"] for k,f in others.items()}
        merits={}
        for label,old in r.items():
            delta=[b["score"]["learner"]-a["score"]["learner"] for a,b in zip(old,current["rows"],strict=True)]
            if sum(delta)>0:
                merits[label]=int(np.argmax(delta))
        for i,c in enumerate(cards):
            gained=[]
            for name,source in r.items():
                if (matched_subset([source[i]],[current["rows"][i]])["outcomes"].get("0_to_1",0)
                    or merits.get(name)==i):
                    gained.append(name)
            threshold=current["rows"][i]["score"]["learner"]>=68
            if not gained and not threshold:
                continue
            for name,path in [("short",pex),*[(k,others[k]) for k in gained]]:
                out=ROOT/f"exam-{n}-{i+1:02}-{name}-cad.json"
                if not out.exists():
                    witness(path,c["id"],out,False,i)
                d=_read(out)
                if d["launches"]!=1 or d["clearance"]["penetration_samples"]:
                    raise ValueError("Native score proof did not replay cleanly")
                proofs[out.name]=_hash(out)
    _write(ROOT/"verification.json",dict(protocol=_hash(PLAN),proofs=proofs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","train70","exam70","train294","exam294","early-report","report","verify"))
    p.add_argument("--feeds",type=Path,default=Path("/tmp/tt25-rallies.json"))
    a=p.parse_args()
    if a.stage=="seal": seal(a.feeds)
    elif a.stage.startswith("train"): train(int(a.stage[5:]),a.feeds)
    elif a.stage.startswith("exam"): evaluate(int(a.stage[4:]),a.feeds)
    elif a.stage=="verify": verify()
    else: report(a.stage=="early-report")
