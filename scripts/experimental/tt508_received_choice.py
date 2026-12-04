"""Compare two intact direct motor maps on the exact same achieved receive."""
from argparse import ArgumentParser
from collections import Counter
from copy import copy, deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt503_factored_servo as phase
from . import tt506_onset_memory as source
from .tt405_physical_batch import Snapshot
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

base = phase.base
ROOT = Path("artifacts/tt508_received_choice")
PLAN = ROOT / "protocol.json"
DATA = ROOT / "branches"
ROLES = ("residual","phased")
SEED = 5081204
FIRST = 12
CAP = 360


class Gate:
    """Only a public change of direction and supported 3-D current view opens a receive."""

    def __init__(self):
        self.active = False
        self.confirm = 0
        self.serial = -1

    def open(self,x):
        if x is None:
            return False
        if x[4]>.8:
            self.active,self.confirm=False,0
        if self.active:
            return False
        if x[4]<-.95 and -1.20<x[1]<.85 and x[2]>.65:
            self.confirm += 1
            if self.confirm>=2:
                self.active = True
                self.serial += 1
                return True
        else:
            self.confirm=0
        return False


def conditions(qref,q0,x,u):
    # Twelve bounded public coordinates. Handoffs are learned from both
    # instantaneous proposals on the SAME sensed arm, not a private plan.
    return np.clip(np.r_[x[[0,2,3,4,5]]/[.22,.17,1.2,1.5,1.6],
                       np.linalg.norm(qref[:5]-q0[:5])/.18,
                       (u[1][:5]-u[0][:5])/.47,
                       np.linalg.norm(u[1][:5]-u[0][:5])/.65],-6.,6.)


def new_actors():
    return base.Player("residual"),phase.Player("phased")


def clone(v):
    w=copy(v)
    w.observed=deepcopy(v.observed)
    if hasattr(v,"prior"):
        w.prior=deepcopy(v.prior)
    return w


def pairs():
    index=[]
    for folder, original, amount in ((phase.ROOT,phase.seal(),24),(source.ROOT/"fresh",source.seal(),12)):
        for i,c in enumerate(original["assessment"][:amount]):
            # Both past player tapes may be used for comparison, but only the
            # alternate factual intervention can supply a matched payoff.
            files = [folder/f"streak-{i:02d}-{m}.json.gz" for m in ROLES]
            if any(not f.exists() for f in files):
                raise ValueError("Only complete existing games qualify as sources")
            index.append((c,files))
    return index


def enroll(tape, paid_stratum):
    offers=tape["placements"]["delivered"]
    if not offers:
        return []
    credit=rally_outcomes(tape["events"])
    proposed=[dict(index=i,begin=o["far_contact"]["step"],
                   end=o["near_bounce"]["step"]+10,legal=credit[i]["legal"],
                   arrival=arrival(tape["events"],o))
              for i,o in enumerate(offers)]
    # One unselected factual opening per source. The second cut is a deeper
    # genuine receipt, enriched alternately with an achieved pay or a fault.
    # Do not replace a missing selected stratum with a favorable materialized case.
    paid = [r for r in proposed[1:] if r["legal"]]
    loss = [r for r in proposed[1:] if not r["legal"]]
    deeper = (paid[min(1,len(paid)-1)] if paid else None) if paid_stratum else (
        loss[-1] if loss else None)
    return [dict(proposed[0],stratum="opening")] + ([dict(deeper,stratum="deeper")] if deeper else [])


def seal():
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():
        plan=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in plan["pins"].items()):
            raise ValueError("Changed original archive or frozen choice protocol")
        return plan
    picks=pairs()
    rng=np.random.default_rng(SEED)
    out=[]
    for w in ("compact","lateral"):
        pool=[(c,p) for c,p in picks if c["exposure"]==w]
        for j,i in enumerate(rng.permutation(len(pool))[:12]):
            c,files=pool[int(i)]
            role=(j+int(w=="lateral"))%2
            path=files[role]
            result=_read(path)
            if not result["complete"]:
                raise ValueError("Incomplete original native roll-in")
            out.append(dict(id=c["id"],exposure=w,rollin=role,source=str(path),
                            cases=enroll(result["points"][0],paid_stratum=(j//2)%2==0)))
    by_w={w:[o for o in out if o["exposure"]==w] for w in ("compact","lateral")}
    out=[o for r in zip(*by_w.values()) for o in r]
    files=[Path(__file__),phase.PLAN,phase.WEIGHTS,base.PLAN,base.ROOT/"residual.npz",
           Path(base.local.partner.__file__),*map(lambda a:Path(a["source"]),out)]
    plan=dict(pins={str(f):_hash(f) for f in files},practice=out,first_batch=FIRST,
              roles=ROLES,suffix_horizon=3,
              holdout_rule="Hold out the entire measured release. TT503 and TT506 source tapes here "
              "are explicitly development, not fresh. Historical TT489 repair/retention group is not "
              "used for the paired fit. All new chronologically learned and fresh holdout starts "
              "will use a separately sealed untouched measured allocation.",
              stop_rule="Finish first twelve source games. Expand to remaining twelve only if at least "
              "four distinct releases materially prefer an option and at least one favors each direction. "
              "Current legal award dominates any comparison of downstream continuation. Never score an "
              "undelivered/different incoming ball or an unresolved horizon as a fault.",
              method="Observe both direct controllers on the actual public TT487 or TT503 roll-in. "
              "Fork before their early elected causal receive, with identical x, q, issued ref, actuator "
              "state, real physical opponent and past events. The chosen map owns the receipt until "
              "official near payment. Both then revert to the same generator of the prefix. Counters "
              "measure actual current legal payoff and up to two new played returns, stopping at "
              "the native terminal. A legal winning ball earns full immediate credit. Outcomes on "
              "different later deliveries describe downstream effect, never identical-contact labels.")
    _write(PLAN,plan)
    return plan


def reconstruct(entry):
    g=_read(Path(entry["source"]))["points"][0]
    case=entry["cases"]
    a,(cam,rig,stride,lo,hi)=base.source.motor.WORLD[0]
    MP=base.source.MP
    c=g["card"]
    ref=np.asarray(_read(base.source.PLAN)["ready"]).copy()
    a.launch(g["shot"],card=c);a.partner.reset(seed=c["seed"])
    eye=MP.Vision(rig,a.control_dt,raw=True)
    eye.eye=MP.LearnedOptics(eye.eye,base.source.G.COURSE.OPTIC)
    actors=new_actors()
    gate=Gate()
    cuts={}
    with patch.object(base.source.motor.C.core,"draw",base.source.motor.draw),base.local.partner.enabled([]):
        for t,recorded in enumerate(g["actions"]):
            if not case or t>max(r["end"] for r in case):
                break
            q=a.joints.copy()
            x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            states=tuple(clone(v) for v in actors) if gate.open(x) else None
            u=tuple(actor.command(x,q,ref,stride,lo,hi) for actor in actors)
            if states is not None:
                for r in case:
                    if r["index"] not in cuts and r["begin"]<=t<=r["end"]:
                        cuts[r["index"]]=Snapshot(a,eye,rig,dict(t=t,x=np.array(x),q=q.copy(),ref=ref.copy(),
                            states=states,feature=conditions(ref,q,x,u).tolist(),
                            option_rates=[rate.tolist() for rate in u],case=r))
            if not np.array_equal(u[entry["rollin"]],recorded):
                raise ValueError(f"Known actual roll-in diverged at {c['id']}/{t}")
            if len(cuts)==len(case):
                break
            a.exchange(recorded,MP.FAR_COMMAND)
            ref=np.clip(ref+np.asarray(recorded)*stride,lo,hi)
    return cuts,g


def suffix(snapshot,selected,rollin):
    a,(cam,rig,stride,lo,hi)=base.source.motor.WORLD[0]
    MP=base.source.MP
    eye,s=snapshot.restore(a,rig)
    actors=tuple(clone(v) for v in s["states"])
    case=s["case"]
    ref=s["ref"].copy()
    received=False
    first_paid=False
    commands=[]
    terminated=False
    start=len(a.events)
    with patch.object(base.source.motor.C.core,"draw",base.source.motor.draw),base.local.partner.enabled([]):
        for t in range(s["t"],s["t"]+CAP):
            if t==s["t"]:
                q,x=s["q"],s["x"]
            else:
                q=a.joints.copy()
                x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            options=[v.command(x,q,ref,stride,lo,hi) for v in actors]
            u=options[rollin if first_paid else selected]
            commands.append(u.tolist())
            ref=np.clip(ref+u*stride,lo,hi)
            _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND)
            paid=rally_outcomes(a.events)[case["index"]:]
            received=bool(paid)
            first_paid=received and paid[0]["legal"]
            if done or capped or sum(v["legal"] for v in paid)>=3:
                terminated=bool(done)
                break
    offer=a.point_placements()["delivered"][case["index"]:case["index"]+1]
    match=bool(offer and arrival(a.events,offer[0])==case["arrival"])
    if not match or not received or paid[0]["reward"] is None:
        payoff=None
    else:
        payoff=paid[0]["reward"]
    return dict(legal=payoff,received=received,match=match,
          powered=bool(received and paid[0]["powered"]),winner=bool(received and paid[0]["won_on_return"]),
          returns=sum(v["legal"] for v in paid),offers=len(paid),terminal=terminated,
          exhausted=len(commands)==CAP,events=a.events[start:],signed=commands)


def open_rows(stage=None):
    q=seal()
    return [v for i,r in enumerate(q["practice"]) if (stage is None or (stage==0)==(i<FIRST))
            for v in (_read(DATA/f"{i:02}-{r['id']}.json")["rows"]
                      if (DATA/f"{i:02}-{r['id']}.json").exists() else [])]


def advantage(row):
    a,b=row["branches"]
    if a["legal"] is None or b["legal"] is None:
        return None
    immediate=b["legal"]-a["legal"]
    # Later counts are meaningful consequences, but not matched contacts.
    # Do not penalize the legal winner merely because there was no next ball.
    later=.23*(b["returns"]-a["returns"]) if (not immediate and a["legal"] and
              all(x["powered"] and not x["winner"] and not x["exhausted"] for x in (a,b))) else 0.
    return immediate+later


def evidence(rows):
    q=dict(paired=0,blank=0,unconfirmed=0,legal_change=Counter(),material=Counter())
    ups,downs=set(),set()
    for r in rows:
        if "branches" not in r:
            q["blank"]+=1
            continue
        score=advantage(r)
        if score is None:
            q["unconfirmed"]+=1
            continue
        a,b=r["branches"]
        q["paired"]+=1
        q["legal_change"][f"{int(a['legal'])}{int(b['legal'])}"]+=1
        q["material"][str(int(np.sign(score)))]+=1
        if score>0:ups.add(r["id"])
        if score<0:downs.add(r["id"])
    q.update(up=sorted(ups),down=sorted(downs),advance=bool(ups and downs and len(ups|downs)>=4))
    return q


def practice(stage,core):
    plan=seal()
    DATA.mkdir(exist_ok=True)
    if stage and not _read(ROOT/"discovery.json")["advance"]:
        raise ValueError("Too little useful and bidirectional complementarity to enlarge cohort")
    base.source.motor.worker([core])
    for i,entry in enumerate(plan["practice"]):
        if (i<FIRST)!=(stage==0):
            continue
        file=DATA/f"{i:02}-{entry['id']}.json"
        if file.exists():
            continue
        cuts,original=reconstruct(entry)
        rows=[]
        for c in entry["cases"]:
            row=dict(id=entry["id"],width=entry["exposure"],rollin=entry["rollin"],case=c)
            if c["index"] in cuts:
                cut=cuts[c["index"]]
                a,b=[suffix(cut,m,entry["rollin"]) for m in range(2)]
                same=(a,b)[entry["rollin"]]
                if same["legal"]!=float(c["legal"]) or any(
                        list(u)!=list(v) for u,v in zip(same["signed"],original["actions"][cut.packet["t"]:])):
                    raise ValueError(f"Exact factual suffix fails at {entry['id']}/{c['index']}")
                row.update(feature=cut.packet["feature"],tick=cut.packet["t"],
                           option_rates=cut.packet["option_rates"],branches=[a,b])
            rows.append(row)
        _write(file,dict(plan=_hash(PLAN),rows=rows))
        print("branch",stage,i,entry["id"],[(r["case"]["index"],advantage(r) if "branches" in r else None) for r in rows],flush=True)
    result=evidence(open_rows(None if stage else 0))
    _write(ROOT/("practice.json" if stage else "discovery.json"),result)
    print(result,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","discovery","expand"))
    p.add_argument("--core",type=int,default=3)
    d=p.parse_args()
    seal() if d.mode=="seal" else practice(int(d.mode=="expand"),d.core)
