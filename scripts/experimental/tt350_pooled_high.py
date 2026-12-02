"""A physical high return may use another independently witnessed high patch."""
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt348_adaptive_far as narrow
from . import tt335_middle_low_supply as later
from .tt258_matched_receives import arrival
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt350_pooled_high")
PLAN=ROOT/"protocol.json"
OP=narrow.STOCK
ACTUAL_LATER=Path("artifacts/tt340_middle_low_practice/ordinary-live.json.gz")
SEED=350021226


def band(x):
    return "left" if x<-.10 else "right" if x>.10 else "middle"


def variants(card,leg,fallback=True):
    ordinary=ORIGINAL_PORTFOLIO(card,leg,fallback)
    if leg!=1:
        return ordinary
    rng=np.random.default_rng([card["reply_seed"],leg,SEED])
    high=list(OP.atlas().route_goals("high_new",rng))
    return [dict(q,rank=j) for j,q in enumerate(high+ordinary[3:])]


ORIGINAL_PORTFOLIO=OP.portfolio


def solve(partner,target,position,velocity,now,**kw):
    best=None
    examined=0
    passed=0
    flight=partner.flight
    verify=partner.impact.verify_approach
    atlas=OP.atlas()
    keys=[k for k in atlas.all if k[1]>=25]
    def assess(incident,stroke):
        nonlocal best,examined,passed
        depart=verify(incident,stroke)
        if depart is None:
            return None
        examined+=1
        path=flight._window(*depart,-1,False,.96,min_y=-1.88)
        if not len(path) or path[:,3].max()<1.25:
            return depart
        prooflist=[p for k in keys if (p:=atlas.screen(path,k))]
        if not prooflist:
            return depart
        bounce=OP.native_bounce(flight,depart,half_width=partner.arena.table_half_width,
                                half_length=partner.arena.table_half_length)
        if bounce is None:
            return depart
        passed+=1
        for proof in prooflist:
            x,y,z=proof["state"][1:4]
            key=(band(x)!=band(target[0]),abs(x-target[0]),proof["radius_m"])
            if best is None or key<best[0]:
                best=(key,stroke,tuple(q.copy() for q in depart),
                      dict(proof,predicted_bounce=bounce.tolist(),tt350_pooled_high=True))
        return depart
    if not partner.verify_approach:
        raise ValueError("The physical opponent must verify the actual planned approach")
    # The ordinary stroke generator still checks the far motor envelope and table clearance.
    with patch.object(partner.impact,"verify_approach",assess):
        exact,note=narrow.high_plan(partner,target,position,velocity,now,**kw)
    chose="original exact" if exact is not None else "none"
    if exact is None and best is not None:
        key,exact,depart,proof=best
        v,w=depart[1].tolist(),depart[2].tolist()
        partner.qualified.append((v,w,proof))
        partner.leg_native_bounces+=1
        partner.leg_geometry+=1
        chose="requested lateral band" if not key[0] else "pooled high fallback"
        note.update(eta_s=float(exact.eta),strike_xyz=depart[0].tolist(),blade_velocity=exact.velocity.tolist(),
                    expected_receive=proof["state"][1:7],predicted_departure=v,predicted_departure_spin=w)
    partner.high_log.append(dict(leg=partner.requests[-1]["leg"],request=target.tolist(),examined=examined,
                                 passed=passed,choice=chose))
    return exact,note


class Partner(OP.CellPartner):
    def _plan(self,*args,**kwargs):
        def route(receiver,*args,**kwargs):
            if (receiver is self and self.requests[-1]["leg"]==self.study_leg
                    and narrow.prior.high_option(self.requests[-1]["sector"])):
                return solve(receiver,*args,**kwargs)
            return narrow.prior.BASE(receiver,*args,**kwargs)
        with patch.object(narrow.prior.mechanics.PracticePartner,"_plan",route):
            return super()._plan(*args,**kwargs)


def setup(a,leg):
    a.partner=Partner(a,fallback=True)
    a.partner.attempts=[]
    a.partner.high_log=[]
    a.partner.study_leg=leg


def first_four(plan,doc):
    originals={r["card"]["id"]:r["stock"] for r in _read(narrow.prior.TAPES)["pairs"]}
    for c in plan["openings"]:
        ident=c["id"]
        f=ROOT/f"opening-{ident}.json.gz"
        if f.exists():continue
        with narrow.prior.centered(doc["ready"]),closing(OP.arena()) as a:
            setup(a,0)
            with patch.object(narrow.prior.mechanics,"_flight_approx",narrow.prior.rank.approximate):
                row=narrow.prior.station.play(a,c,doc["shots"][str(ident)])
            old=originals[ident]
            pre=[s["placements"]["requested"][0] for s in (old,row)]
            if any(pre[0][k]!=pre[1][k] for k in ("observed_ball","observed_incoming","observed_spin",
                                                "carriage","time_s","portfolio")):
                raise ValueError("Pre-strike arrival changed")
            _write(f,dict(protocol=_hash(PLAN),point=row,search=a.partner.high_log))
            print("opening",ident,[q["state"][:4] for q in row["observations"][0].get("proofs",[]) if q["cell"][1]>=25],flush=True)


def later_test(c,source,ready,role):
    ident=c["id"]; f=ROOT/f"later-{ident}-{role}.json.gz"
    if f.exists():return
    prior=later.feed_prefix(c,source,1)
    if prior is None:
        _write(f,dict(protocol=_hash(PLAN),id=ident,source_score=source["score"],eligible=False))
        return
    n=prior["prefix_controls"]
    portfolio=variants if role=="pooled" else ORIGINAL_PORTFOLIO
    with (patch.object(OP,"portfolio",portfolio),later.native.driver.enabled(),
          narrow.prior.centered(ready),closing(OP.arena()) as a):
        if role=="pooled":setup(a,1)
        a.launch(source["shot"],card=c);a.partner.reset(seed=c["seed"])
        trace=later.native.Trace(a); us=[]
        with patch.object(a,"_contacts",trace.capture):
            for t in range(a.max_steps):
                u=source["actions"][t] if t<n else np.zeros(a.action_size)
                _,_,end,cap,_=a.exchange(u,np.zeros(5));us.append(list(u))
                if end or cap or t>=n and a.rival_returns>=2 and a._last_hitter==1:break
        events=a.events; placements=a.point_placements()
        if (arrival(events,placements["delivered"][0])!=prior["input_before_paid"]
                or digest_json(us[:n])!=prior["commands_sha256"]
                or digest_json([e for e in events if e["time"]<=n*later.native.DT+1e-9])!=prior["source_native_prefix_sha256"]):
            raise ValueError("Own legal return or its pre-strike context changed")
        offer=next((o for o in placements["delivered"] if o["leg"]==1),None)
        path=later.timed_path(trace,offer,events) if offer else np.empty((0,10))
        actual=[p for p in OP.atlas().scan(path) if p["cell"][1]>=25] if len(path) else []
        req=next((r for r in placements["requested"] if r["leg"]==1),None)
        if req and req["portfolio"]!=portfolio(c,1):
            raise ValueError("Actual prospective high draws changed")
        report=[r for r in a.partner.reports if r["leg"]==1]
        if offer and not (req and req["commit_time_s"]<offer["far_contact"]["time"]):
            raise ValueError("The physical opponent did not commit before its strike")
        _write(f,dict(protocol=_hash(PLAN),id=ident,eligible=True,delivered=bool(offer),proofs=actual,
                      case=prior,actions=us,events=events,placements=placements,search=getattr(a.partner,"high_log",[]),
                      reports=report,path=path.tolist()))
        print("later",ident,role,bool(offer),[s["state"][1:4] for s in actual],flush=True)


def run():
    base=_read(narrow.prior.PLAN)
    early=_read(narrow.PLAN)["cards"]
    games=_read(ACTUAL_LATER)
    plan=dict(openings=early,cards=games["cards"],inputs={str(f):_hash(f) for f in (
        Path(__file__),narrow.PLAN,Path(narrow.__file__),ACTUAL_LATER,narrow.ROOT/"results.json",OP.ROUTES,OP.ATLAS)},
        method="First reissue the four known high opportunities and the moderate control. The opponent honors the exact target when it can. On high requests it can also commit to one of the independently witnessed high patches. Prefer the requested lateral band, record pooled high fallbacks separately. All offered flights regraded after the real far strike, independently of planner certificates. Then reissue all eight TT340 ordinary starts with their same previously earned first reward and the near arm holding its reference thereafter. New high portfolios from independent reply seed. Include every deficit and far failure. Physical supply on two independent later states plus no new eligible far failures would justify active learning games.")
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=plan:
        raise ValueError("Assignment changed")
    _write(PLAN,plan)
    first_four(plan,base)
    for c,row in zip(games["cards"],games["rows"],strict=True):
        for role in ("ordinary","pooled"):
            later_test(c,row,games["ready"],role)


if __name__=="__main__":
    run()
