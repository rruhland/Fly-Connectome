"""Exact reached short/long and paid comparisons for a fixed learned servo delay correction."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import tt567_delay_inverse as D, tt522_velocity_tempo as mechanics, tt533_coupled_course as snapshots
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T=D.T;ROOT=D.ROOT
PLAN=ROOT/"physical-protocol.json";RESULT=ROOT/"physical-results.json"


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError("Changed physical source or compensator")
        return p
    q=_read(D.RESULT)
    if not q["advance"]:raise ValueError("Failed actuator or headroom conditions before native exam")
    previous={v["id"] for v in _read(D.fit.PLAN)["roots"]}
    rows=[];seen=set()
    for kind,w,n in (("short","compact",2),("short","lateral",2),("long","compact",1),
                     ("long","lateral",1),("legal","compact",1),("legal","lateral",1)):
        A=[v for v in q['archive']if v['kind']==kind and v['width']==w and v['id']not in previous
           and v['leg']<=10 and (v['eligible']or kind=="long")]
        A.sort(key=lambda v:(not (kind=='long' and v['id']==15571),v['leg']==0,
                    digest_json([D.SEED,v["id"],v["leg"],v["kind"]])))
        for v in A:
            if v["id"] in seen:continue
            rows.append(dict(**{k:v[k]for k in ("id","key","width","leg","paid","kind","source","eligible","material")},index=len(rows)))
            seen.add(v["id"]);n-=1
            if n==0:break
        if n:raise ValueError(f"Cannot fill actual outcome stratum {kind}/{w}")
    deps=[Path(__file__),D.PLAN,D.RESULT,Path(D.__file__),T.C.CORPUS,T.RULE,Path(snapshots.__file__),
          *[Path(q["source"])for q in rows],Path(T.C.NEAR.local.partner.__file__)]
    p=dict(schema="tt567-real-body-delay-inverse-eight-receptions",cases=rows,pins={str(f):_hash(f)for f in deps},
        comparison="Single fixed TT545 learned joint-response lead versus literally zero. Eight actual reached archive shots on original TT503 and TT478; four touched short faults, two touched long faults with explicit weak headroom, two previous paid controls. Exclude TT545 conditioning roots. Paired restored helper state and exact previous signed/public prefix, no new seeds or independent launches. Near feedback receives no contact clock/official outcomes, tracker materiality measured only after commands.",
        gate="Both earlier paid controls retained; at least two previously missed exact same incoming balls new legal+powered, with at least one actually returned following ball. Additionally require measured first-command authority aligned with the desired incremental encoder effect in at least two matched roots. Otherwise stop without a dose sweep or fresh launches.",
        proof="Zero must exactly reproduce the prior stock action, public optical+encoder data and physical events. Compare actual q next clock from identical reached precommand state and actual achieved racket local motion at first contact separately from paid result. A true unanswered win retains current legal credit, no fault added for unavailable far reply.")
    _write(PLAN,p);return p


def wrapper(base,prev):
    return D.Servo(base,prev)


def first_effect(a,b):
    moves={r["t"]:r for r in b["moves"]}
    A={r["t"]:r for r in a["public"]};B={r["t"]:r for r in b["public"]}
    changed=next((i for i in sorted(A.keys()&B.keys())if A[i]["u"]!=B[i]["u"]),None)
    if changed is None or changed+1 not in A or changed+1 not in B:return None
    i=changed
    if any(A[i][k]!=B[i][k]for k in ("x","q","ref")):
        raise ValueError("First materialized action did not have an identical sensor/body state")
    z=moves[i];actual=np.asarray(B[i+1]["q"])[:5]-A[i+1]["q"][:5]
    modeled=np.asarray(z["modeled_advance"]);wish=np.asarray(z["requested_advance"])
    return dict(clock=i,delta_max=float(max(abs(np.asarray(B[i]["u"])-A[i]["u"]))),
        actual_attained_delta=actual.tolist(),model_delta=modeled.tolist(),desired_delta=wish.tolist(),
        sign_alignment=float(actual@wish/max(1.e-12,np.linalg.norm(actual)*np.linalg.norm(wish))),
        model_fraction=float(actual@modeled/max(1.e-12,modeled@modeled)),
        actual_norm_mrad=float(np.linalg.norm(actual)*1000.))


def path(c):return ROOT/f"case-{c['index']:02}-{c['id']}.json.gz"


def run_one(c,W):
    w=W[c["key"]];old=_read(Path(c["source"]))["branch"]
    cut=w['receipt'][c['leg']]['cut'];first_q=cut["previous_q"]
    original=T.tilt.clone
    with patch.object(T.M.C.core,"draw",T.family_law(w)),T.C.NEAR.local.partner.enabled([]):
        s=T.prepare(w,c);state=snapshots.freeze_helpers()
        branches=[]
        for n in (0.,1.):
            snapshots.restore_helpers(state)
            with patch.object(T.tilt,"clone",lambda actor:wrapper(original(actor),first_q)):
                branches.append(T.branch(w,c,s,n))
    a,b=branches
    if any(a[k]!=old[k]for k in ("events","public","placements","target","next_own","incoming")):
        raise ValueError("Zero physical replay does not reproduce earlier unchanged TT503")
    v=T.compare(a,b);contact=a["target_contact"];at=b["target_contact"]
    v.update(first_encoder_effect=first_effect(a,b),stock_contact_clock=None if not contact else contact["time"],
        lead_contact_clock=None if not at else at["time"],
        velocity_change_at_stock_contact=None if not contact else mechanics.motion_diff(a,b,contact["time"],cut["x"]),
        velocity_change_at_lead_contact=None if not at else mechanics.motion_diff(a,b,at["time"],cut["x"]),
        material_clock_count=sum(np.max(abs(np.asarray(z["actual_delta"])))>.025 for z in b["moves"]),
        constrained_ratio=sum(z["fraction_lead_achievable"]<.4for z in b["moves"])/max(1,len(b["moves"])))
    return T.C.servo.util.normalize(dict(case=c,cut=cut,source_zero_bitwise=True,
        frozen_prefix_signed=w["actions"][:s["t"]],branches=dict(zero=a,lead=b),native_contrast=v,
        protocol_sha256=_hash(PLAN),setup_cpu_s=s["prefix_cpu_s"]))


def report(rows):
    gains=[q["case"]["id"]for q in rows if (v:=q["native_contrast"])["same_incoming"]and v["stock"]==0 and v["alt"]==1 and v["alt_power"]]
    spoilers=[q["case"]["id"]for q in rows if (v:=q["native_contrast"])["same_incoming"]and v["stock"]==1 and v["alt"]==0]
    powered_follow=[q["case"]["id"]for q in rows if q["case"]["id"]in gains and q["native_contrast"]["alt_next"]]
    authority=[q["case"]["id"]for q in rows if (x:=q["native_contrast"]["first_encoder_effect"])is not None and
               x["sign_alignment"]>.2 and x["actual_norm_mrad"]>=.5 and q["native_contrast"]["material_clock_count"]>=2]
    safety=dict(two_new_real_powered=len(gains)>=2,no_paid_spoilage=not spoilers,
                at_least_one_unassisted_following=bool(powered_follow),two_physical_motion_effects=len(authority)>=2)
    r=dict(protocol_sha256=_hash(PLAN),pairs=len(rows),gate=safety,advance=all(safety.values()),
           actual_rescue_ids=gains,actual_paid_losses=spoilers,
           actual_following_pay_ids=powered_follow,early_achieved_motion_ids=authority,
           rows=[dict(case=q["case"],native_contrast=q["native_contrast"],
               cpu_s=q["setup_cpu_s"]+sum(z["cpu_s"]for z in q["branches"].values()))for q in rows])
    _write(RESULT,r);print("TT567 physical",safety,gains,spoilers,flush=True);return r


def play(core):
    p=seal();T.init([core]);W=T.WORK_STOCK
    rows=[]
    for c in p["cases"]:
        f=path(c)
        if f.exists():
            x=_read(f)
            if x["protocol_sha256"]!=_hash(PLAN):raise ValueError("Stale earned tape")
        else:
            x=run_one(c,W);_write(f,x)
        rows.append(x);z=x["native_contrast"]
        print("TT567",c["id"],c["leg"]+1,c["kind"],z["stock"],z["alt"],
              z["alt_power"],z["material_clock_count"],flush=True)
    report(rows)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__);a.add_argument("stage",choices=("seal","play"));a.add_argument("--core",type=int,default=0)
    q=a.parse_args();play(q.core) if q.stage=="play" else seal()
