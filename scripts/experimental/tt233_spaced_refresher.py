"""Test one brief, receive-matched short refresher of an already long-playing learner."""
import argparse
from ast import literal_eval
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

from . import tt189_short_exposure as drill, tt211_open_short_scaffold as open_arm
from . import tt229_matched_curriculum_retention as gate, tt230_sustained_short_origin as prior
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write
from .tt39_rally_witness import witness
from .tt109_course_gzip import CourseGzip
from .tt111_course_report import summarize,validate
from .tt120_native_continuation import ContinuePlayer
from .tt80_course_report import matched_subset

ROOT=Path("artifacts/tt233_spaced_refresher")
PLAN=ROOT/"protocol.json"
ATTACHED=ROOT/"control.json"
START=prior.ROOT/"live-48.json.gz"
HELD_REF=prior.ROOT/"short-final.json.gz"
CAP_LIVE=ROOT/"capped.json.gz"
CAP_BANK=ROOT/"cap-boundary.json.gz"
OPEN_LIVE=ROOT/"reopened.json.gz"
EXAM=ROOT/"assessment.json.gz"
AT=48
N=8
SEED=233205141
course,season,mpc=drill.course,drill.season,drill.mpc
weights=drill.weights


def seal(feeds):
    ROOT.mkdir(exist_ok=True,parents=True)
    criterion=_read(gate.ROOT/"results.json")
    tests=criterion["groups"]
    sg,og=(tests[k] for k in ("short_after","ordinary_after"))
    passed=og["games"]==sg["games"]==16 and sg["own"]>og["own"]
    if not passed:
        _write(ROOT/"closed-gate.json",dict(reason="TT229 endpoint gate did not pass",short=sg["own"],ordinary=og["own"]))
        return
    # Formula uses only the checkpoint schedule and the registered course size.
    if AT!=max(k for k in range(12,prior.N+1,12) if k+2*N<=prior.N):
        raise ValueError("Expected latest immutable checkpoint with two full blocks")
    p=_read(prior.PLAN)
    cur=_read(START)
    if (p["practice"]!=cur["cards"] or len(cur["rows"])!=AT or cur["checkpoint_sha256"]!=_hash(weights(START))):
        raise ValueError("Wrong immutable late active bank")
    with np.load(weights(START)) as f:
        serial=int(f["serial"])
    if serial!=_read(open_arm.ROOT/"results.json")["continued_bank"]["serial"]+AT:
        raise ValueError("Wrong aligned elapsed-game boundary")
    initial_cards=p["practice"][AT:AT+N]
    reopen=p["practice"][AT+N:AT+2*N]
    held=p["assessment"]
    if held!=_read(open_arm.PLAN)["assessment"] or len(held)!=16:
        raise ValueError("Wrong fixed independent held roster")
    measured=mpc.measured_launches(feeds)
    def fp(c):
        return tuple(v for k,v in sorted(measured[c["id"]].items()) if k!="id")
    if {fp(c) for c in initial_cards}&{fp(c) for c in reopen}:
        raise ValueError("The trial's real reopening roster overlaps the short revisits")
    past=[*_read(drill.PLAN)["practice"],*_read(open_arm.full.PLAN)["practice"]]
    if {fp(c) for c in past}&{fp(c) for c in held} or {c["id"] for c in past}&{c["id"] for c in held}:
        raise ValueError("A fixed exam measurement was practiced")
    used_seed={c["seed"] for c in past+held}
    used_reply={c["reply_seed"] for c in past+held}
    rng=np.random.default_rng(SEED)
    def fresh(used):
        i=int(rng.integers(1,2**30))
        while i in used:
            i=int(rng.integers(1,2**30))
        used.add(i)
        return i
    capped=list(initial_cards)
    for cycle in range(15):
        for i in rng.permutation(N):
            c=initial_cards[int(i)]
            cap_card=dict(drill.history.learner.trial.card(c["id"],"full",96+len(capped),fresh(used_seed)),
                          reply_seed=fresh(used_reply),profile="reach",opening="random")
            capped.append(cap_card)
    inputs=(gate.ROOT/"results.json",gate.PLAN,prior.PLAN,START,weights(START),
            open_arm.PLAN,open_arm.full.PLAN,drill.PLAN,feeds,mpc.BANK,course.OPTIC,course.PRACTICE)
    plan=dict(schema="tt233-spaced-short-refresher-1",practice=capped,reopen=reopen,assessment=held,
        latest_aligned_local_game=AT,elapsed_full_games=32+AT,start_serial=serial,
        initial_digest=cur["rows"][-1]["memory"]["after"],restart_seed=SEED,
        gate=dict(short_held_endpoint=sg["own"],unrestricted_held_endpoint=og["own"],passed=True),
        input_sha256={str(f):_hash(f) for f in inputs},
        rule="One brief deliberate short-practice revisit after eighty real unrestricted continuation points from the original achieved short bank. Start exactly at TT230 local game 48; no checkpoint selection by score. Replace only its next eight recorded ordinary training points with the same number of completed physically received balls under a max-three-own cap. First use precisely the eight originally assigned launch/draw streams; then shuffled replays of those eight launch measurements with completely fresh unrestricted opponent draw streams. Preserve paid updates and all native misses. The last cap follows only a paid own landing, never labels a cut receive as missed. Reopen on precisely the next eight identical TT230 game assignments, ordinary learning active and normal 240 ceiling, no short caps. The reference is the same ancestor in the existing smooth full-game course. Freeze attained comparison banks on all 16 existing TT230 held assignments; use their exact common draw streams, no response outcome or future seed given to the learner. These measurements informed prior studies, but there is no refit or selection based on the refresher outcomes. All zero points count and no capped drill can count toward a long-rally record.",
        interpretation="Judge as a single fixed total intervention. Number of starts and the mix of situations differ at equal refresher receives. Subsequent trajectories and exposure can differ during the same eight reopened assignments, so report them rather than treating them as matched receives. No reroll or second intervention on a negative result.")
    if PLAN.exists() and _read(PLAN)!=plan:
        raise ValueError("Changing the prespecified refresher")
    _write(PLAN,plan)
    _write(ROOT/"reopen-plan.json",dict(practice=reopen,parent=_hash(PLAN)))
    print("sealed TT233 boundary",AT,serial,"TT229",sg["own"],og["own"],"reopen",[c["id"] for c in reopen],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p["input_sha256"].items()):
        raise ValueError("A fixed source or roster changed")
    return p


def attach():
    p=checked()
    final=_read(prior.LIVE)
    expected=_read(prior.PLAN)["practice"]
    if final["cards"]!=expected or len(final["rows"])!=prior.N or _hash(weights(prior.LIVE))!=final["checkpoint_sha256"]:
        raise ValueError("The whole ordinary continuation is not ready yet")
    window=final["rows"][AT:]
    if _read(START)["rows"]!=final["rows"][:AT] or window[0]["memory"]["before"]!=p["initial_digest"]:
        raise ValueError("The uninterrupted control must share the exact start")
    ordinary=window[:N]
    for c,r in zip(expected[AT:],window,strict=True):
        validate(c,r)
    receives=sum(len(drill.received(r)) for r in ordinary)
    if receives<1 or receives>294:
        raise ValueError("Expected one modest dose of actual completed receives")
    info=dict(plan=_hash(PLAN),historical_card_count=N,dose=receives,control=_hash(prior.LIVE),
        control_weights=_hash(weights(prior.LIVE)),earned=sum(r["score"]["learner"] for r in ordinary),
        trained_indexes=[AT+1,AT+N],reopened_indexes=[AT+N+1,AT+2*N],
        from_actual_all64=True)
    if ATTACHED.exists() and _read(ATTACHED)!=info:
        raise ValueError("Changed fixed ordinary exposure control")
    _write(ATTACHED,info)
    print("TT233",receives,"reference completed receives",info["earned"],"earned",flush=True)


def control():
    a=_read(ATTACHED)
    if (a["plan"]!=_hash(PLAN) or a["control"]!=_hash(prior.LIVE) or a["control_weights"]!=_hash(weights(prior.LIVE))):
        raise ValueError("The attached actual control changed")
    return a


def _play(feed,src,plan,name,n,cap=240,frozen=False,wrap=None):
    deck="assessment" if frozen else "practice"
    a=argparse.Namespace(feeds=feed,cap=cap,mode="frozen" if frozen else "live",deck=deck,
                        n=n,resume=name.exists(),fresh_practice_draws=not frozen)
    with patch.object(season,"Player",ContinuePlayer):
        if wrap is None:
            drill.history.learner.evaluate(a,src,plan,name)
        else:
            with patch.object(mpc,"play",wrap),patch.object(course,"_checkpoint_writer",lambda _:CourseGzip()):
                drill.history.learner.evaluate(a,src,plan,name)


def capped(feeds):
    p=checked(); info=control(); dose=info["dose"]
    out=_read(CAP_LIVE) if CAP_LIVE.exists() else {"rows":[]}
    hist=out["rows"]; done=sum(len(drill.received(r)) for r in hist); ix=len(hist)
    reference=_read(prior.LIVE)["rows"][AT:AT+N]
    prior_actor=mpc.play
    if done<dose:
        def play(*v,**kw):
            nonlocal done,ix
            if done==dose:
                raise drill.DoseReached
            cap=drill.dynamic_cap(done,dose)
            t=monotonic()
            r=prior_actor(*v[:13],cap,*v[14:],**kw)
            validate(v[7],r)
            ledger=drill.interpret(r,cap)
            exact=None
            if ix<N and r["memory"]["before"]==reference[ix]["memory"]["before"]:
                old=reference[ix]
                k=len(r["actions"])
                prefix=[e for e in old["events"] if e["time"]<=k*mpc.DT+1.e-7]
                exact=(r["actions"]==old["actions"][:k] and digest_json(r["events"])==digest_json(prefix))
                if not exact:
                    raise ValueError("Same bank and assigned draw unexpectedly changed before the early end")
            ix+=1
            done+=ledger["offered"]
            if done>dose:
                raise ValueError("Crossed the exact exposure unit")
            r["drill"]=dict(ledger,cumulative_attempts=done,practice_index=ix,original_prefix_exact=exact,
                            real_play_wall_s=monotonic()-t,insulated_from_milestone=True)
            print("refresher",ix,v[7]["id"],"own",ledger["paid"],"attempts",done,"of",dose,flush=True)
            return r
        try:
            _play(feeds,START,PLAN,CAP_LIVE,len(p["practice"]),cap=6,wrap=play)
        except drill.DoseReached:
            pass
    out=_read(CAP_LIVE)
    if done!=dose or out["rows"][-1]["drill"]["cumulative_attempts"]!=dose:
        raise ValueError("Did not reach exactly the observed original dose")
    if _hash(weights(CAP_LIVE))!=out["checkpoint_sha256"]:
        raise ValueError("Defective chronological checkpoint")
    weights(CAP_BANK).write_bytes(weights(CAP_LIVE).read_bytes())
    _write(CAP_BANK,{**out,"cards":p["practice"][:len(out["rows"])],"actual_receives":dose,
                    "source_control":_hash(ATTACHED),"start_serial":p["start_serial"]})


def reopen(feeds):
    p=checked(); attach=control()
    plan=ROOT/"reopen-plan.json"
    if _read(plan)!={"practice":p["reopen"],"parent":_hash(PLAN)} or _read(CAP_BANK)["actual_receives"]!=attach["dose"]:
        raise ValueError("Wrong sealed reopened or matched trained checkpoint")
    orig=mpc.play
    def stamp(*v,**kw):
        t=monotonic()
        r=orig(*v,**kw)
        validate(v[7],r)
        if r["events"][-1]["kind"] not in ("point","timeout","let") and r["score"]["returns"]<240:
            raise ValueError("Reopened learner did not play a complete standard point")
        r["refresher_reopen"]=dict(actor_wall_s=monotonic()-t,unshortened=True)
        return r
    _play(feeds,CAP_BANK,plan,OPEN_LIVE,len(p["reopen"]),wrap=stamp)


def exam(feeds):
    p=checked(); control()
    if len(_read(OPEN_LIVE)["rows"])!=len(p["reopen"]):
        raise ValueError("All full reopening games must finish")
    _play(feeds,OPEN_LIVE,PLAN,EXAM,len(p["assessment"]),frozen=True)


def _origin(after,serial,span):
    with np.load(weights(after)) as f:
        tags=[v[1] for v in map(literal_eval,f["tags"]) if v[0]=="live"]
        if int(f["serial"])!=serial+span:
            raise ValueError("Exact serial did not advance through both phases")
    return tags


def report():
    p=checked(); a=control(); ref=_read(prior.LIVE)
    cap=_read(CAP_BANK); opened=_read(OPEN_LIVE)
    g0=open_arm.id_line(cap,p["practice"][:len(cap["rows"])],p["initial_digest"],False)
    g1=open_arm.id_line(opened,p["reopen"],g0,False)
    short=cap["rows"]; all_original=ref["rows"]
    total=0
    for r in short:
        ledger=drill.interpret(r,drill.dynamic_cap(total,a["dose"]))
        total+=ledger["offered"]
        if (r["drill"]["cumulative_attempts"]!=total or
            any(r["drill"][k]!=v for k,v in ledger.items())):
            raise ValueError("Native capped point exposure does not verify")
    if total!=a["dose"]:
        raise ValueError("Both short and full exposure counts must agree")
    x=_read(HELD_REF)
    cards=p["assessment"]
    open_arm.id_line(x,cards,all_original[-1]["memory"]["after"],True)
    y=_read(EXAM)
    open_arm.id_line(y,cards,g1,True)
    base=all_original[AT:AT+N]; old_open=all_original[AT+N:]
    if len(old_open)!=N:
        raise ValueError("Need the complete uninterrupted reopening comparison")
    serials=_origin(OPEN_LIVE,p["start_serial"],len(short)+N)
    if len(serials)!=768:
        raise ValueError("Wrong motor capacity")
    retained=dict(same_ancestor=sum(i<=p["start_serial"] for i in serials),
                  earned_capped=sum(p["start_serial"]<i<=p["start_serial"]+len(short) for i in serials),
                  earned_after_open=sum(i>p["start_serial"]+len(short) for i in serials))
    cap_quality={n:drill.training_summary(r,c) for n,r,c in (("uninterrupted",base,False),("refresher",short,True))}
    follow={k:drill.training_summary(v,False) for k,v in (("uninterrupted",old_open),("refresher",opened["rows"]))}
    follow["refresher"]["gameplay_wall_s"]=sum(r["refresher_reopen"]["actor_wall_s"] for r in opened["rows"])
    h={n:summarize(cards,r) for n,r in (("uninterrupted",x["rows"]),("refresher",y["rows"]))}
    ex=open_arm.compared(cards,x["rows"],y["rows"])
    next_native=open_arm.compared(p["reopen"],old_open,opened["rows"])
    prospect=ex["delta"]["sum"]>0 and h["refresher"]["at_least_15"]>=h["uninterrupted"]["at_least_15"]
    _write(ROOT/"results.json",dict(plan=_hash(PLAN),control=_hash(ATTACHED),
         originals=dict(held=_hash(HELD_REF),uninterrupted_bank=_hash(weights(prior.LIVE))),
         refreshed=dict(held=_hash(EXAM),latest_bank=_hash(weights(OPEN_LIVE)),final_digest=g1,retained_rows=retained,
                        final_serial=p["start_serial"]+len(short)+N),
         equal_refresher_dose=cap_quality,reopened_training=follow,paired_reopening=next_native,
         reopening_scores={k:summarize(p["reopen"],v) for k,v in (("uninterrupted",old_open),("refresher",opened["rows"]))},
         held=h,paired_held=ex,positive_retained_screen=prospect))
    print("TT233 reopened",[(k,v["paid"]) for k,v in follow.items()],"held",[(k,v["own"]) for k,v in h.items()],"retain",prospect,flush=True)


def verify():
    p=checked();control()
    r=_read(ROOT/"results.json")
    proofs={}
    for scope, cards, paths, offsets in (("reopen",p["reopen"],(prior.LIVE,OPEN_LIVE),(AT+N,0)),
                                         ("exam",p["assessment"],(HELD_REF,EXAM),(0,0))):
        a,b=(_read(f)["rows"][i:i+len(cards)] for f,i in zip(paths,offsets,strict=True))
        pair=r["paired_reopening" if scope=="reopen" else "paired_held"]
        winner=int(np.argmax(pair["release_deltas"])) if pair["delta"]["sum"]>0 and scope=="exam" else None
        for j,c in enumerate(cards):
            flip=matched_subset([a[j]],[b[j]])["outcomes"].get("0_to_1",0)
            record=b[j]["score"]["learner"]>=68
            if flip or winner==j or record:
                for k,(path,offset) in enumerate(zip(paths,offsets,strict=True)):
                    if record and not (flip or winner==j or k==1):
                        continue
                    role=("uninterrupted","refresher")[k]
                    out=ROOT/f"{scope}-{j+1:02}-{role}-cad.json"
                    if not out.exists():
                        witness(path,c["id"],out,False,j+offset)
                    d=_read(out)
                    if d["launches"]!=1 or d["clearance"]["penetration_samples"]:
                        raise ValueError("A native witness did not replay")
                    proofs[out.name]=_hash(out)
    _write(ROOT/"verification.json",dict(plan=_hash(PLAN),proofs=proofs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","attach","capped","reopen","exam","report","verify"))
    p.add_argument("--feeds",type=Path,default=Path("/tmp/tt25-rallies.json"))
    a=p.parse_args()
    if a.stage=="seal": seal(a.feeds)
    elif a.stage=="attach": attach()
    elif a.stage in ("capped","reopen","exam"): globals()[a.stage](a.feeds)
    elif a.stage=="report": report()
    else: verify()
