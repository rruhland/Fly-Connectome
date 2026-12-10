"""Actually play the frozen pupil at wholly held-out reached practice cuts."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tt553_preference_fit as F
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

R=F.R;S=R.S
PLAN=F.ROOT/"direct-physical-protocol.json"
OUT=F.ROOT/"direct-physical-results.json"


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Direct comparison changed after enrollment')
        return p
    D=_read(F.DIAG)
    if not D['gate']['two_corroborated_active']:raise ValueError("No evidence of meaningful physical competence support")
    p=dict(schema="tt553-physical-not-predicted-retention",
        parents={str(k):_hash(k)for k in (R.PLAN,R.RESULT,F.TRAIN,F.DIAG)},
        pins={str(k):_hash(k)for k in (Path(__file__),Path(F.__file__),F.TRAIN,F.DIAG,R.PLAN,R.RESULT)},
        decision="Evaluate unchanged signed direct learner on all sixteen already assigned reached cuts, fitting strictly without any example from that release. Use ordinary live camera/body history and stock exactly through the original cut. The camera detects support unassisted; only the evaluation harness restores original stock for the next receive to match acquisition attribution. Score actual physically earned current and then next returns, never a forecast or activation as a loss. Open the fixed six fresh after at least two positive paired outcomes (including an actual newly paid answer) while losing at most one formerly paid control outcome, including the genuinely received next ball. No fit or threshold altered.")
    _write(PLAN,p);return p


def course_path(i):return F.ROOT/f"direct-development-{i:02d}.json.gz"


def point(c,cut,docket):
    p=R._read(Path(c["source"]))["points"][0]
    X=S.C.seg if hasattr(S.C,'seg') else S.C
    a,res=S.M.WORLD[0];camera,rig,stride,lo,hi=res
    card=p["card"];shot=p["shot"]
    eye=S.V.Interleaved(rig,a.control_dt,False)
    a.launch(shot,card=card);a.partner.reset(seed=card["seed"])
    learner=F.Player("learned",docket);base=R.rails.stock.Player("phased")
    ref=np.asarray(_read(S.C.NEAR.source.PLAN)["ready"]).copy()
    A=[];changed=[];own=0;far=0;done=cap=bounded=False
    leg=c["leg"];start=process_time()
    with patch.object(S.M.C.core,"draw",S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            if t>=cut["t"]+R.CAP:
                bounded=True;break
            q=a.joints.copy();_,x,_,_,_=eye.step(t,camera,q)
            u0=base.command(x,q,ref,stride,lo,hi)
            u1=learner.command(x,q,ref,stride,lo,hi)
            if t<cut['t']:
                if not np.array_equal(u0,p["actions"][t]):raise ValueError("Learned experimental prefix not stock identical")
            if t==cut['t']:
                if (x.tolist()!=cut['x'] or q.tolist()!=cut['q'] or ref.tolist()!=cut['ref'] or
                    u0.tolist()!=cut['u'] or digest_json(A)!=cut['actual_signed_prefix_sha256']):
                    raise ValueError("Reached direct cut is not the actual teacher/practice physical state")
            enrolled=t>=cut['t'] and own<leg+1
            u=u1 if enrolled else u0
            if enrolled and np.max(abs(u-u0))>.025:
                changed.append(t)
            A.append(u.tolist())
            _,_,done,cap,info=a.exchange(u,S.MP.FAR_COMMAND)
            ref=np.clip(ref+stride*u,lo,hi)
            for e in info["events"]:
                if e["kind"]!="legal_return":continue
                if e["side"]==-1:far+=1
                elif far:own+=1
            if done or cap or own>=leg+2:break
    e=dict(events=a.events,placements=a.point_placements())
    test=R.pair_result(e,leg);stock=R.pair_result(p,leg)
    matched=bool(test and test['incoming']==c['arrived']==stock['incoming'])
    if not matched:raise ValueError("Held pupil's current physical incoming differed")
    value=None if bounded or cap else R.compare(stock,test)
    if value and not changed and np.array_equal(A,p["actions"][:len(A)]):
        raise ValueError("Change credited to an unchanged physical action")
    return S.C.servo.util.normalize(dict(id=c["id"],leg=leg,card=card,shot=shot,actions=A,**e,
        original=stock,graded=test,compared=value,ended=done,cutoff=bool(cap or bounded),
        material_changed=len(changed),changed_clocks=changed,native_same_flight=matched,
        protocol_sha256=_hash(PLAN),cpu=process_time()-start,owned_only_current=True,
        training_ids=[r['id']for r in docket["lessons"]]))


def play(core):
    plan=seal();R.S.C.worker([core]);p=R.seal();D=_read(F.TRAIN)
    proof=[]
    for c in p["assignments"]:
        i=c["index"];f=course_path(i)
        if not f.exists():
            old=_read(R.role_path(c,"half"))
            if old["cut"] is None:row=dict(id=c['id'],leg=c['leg'],no_public_cut=True,compared=None,
                                               protocol_sha256=_hash(PLAN),original=old["original"])
            else:
                packet=dict(D,lessons=[r for r in D["lessons"] if r["id"]!=c["id"]])
                row=point(c,old["cut"],packet)
            _write(f,row)
        else:row=_read(f)
        if row["protocol_sha256"]!=_hash(PLAN):raise ValueError("Stale physical learner tape")
        print("TT553 trained direct",c['id'],row['compared'],row.get('material_changed',0),flush=True)
        proof.append(row)
    ups=[r for r in proof if r["compared"] is not None and r["compared"]>0]
    paid_losses=[r for r in proof if r["original"]["legal"] and r["compared"] is not None and r["compared"]<0]
    g=dict(two_real_gains=len(ups)>=2,at_least_one_new_powered=any(r["compared"]==1 and r["graded"]["powered"] for r in ups),
           at_most_one_paid_spoilied=len(paid_losses)<=1)
    _write(OUT,dict(protocol_sha256=_hash(PLAN),advance=all(g.values()),gate=g,
        rows=[{k:r[k]for k in ("id","leg","original","graded","compared","material_changed","native_same_flight","cpu")if k in r}for r in proof]))
    print("TT553 physically tested direct gate",g,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--core",type=int,default=0);play(p.parse_args().core)
