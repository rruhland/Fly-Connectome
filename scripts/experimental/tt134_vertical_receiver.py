"""One causal height/vz correction on each of two different physical arrivals."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt129_reopen as earlier
from . import tt134_teacher_state as fixed
from .tt75_forward_install import Session
from .tt4_transfer_trial import _hash,_read,_write

tt, mj, ROOT = fixed.tt, fixed.mj, fixed.ROOT
PLAN, OUT = ROOT/"vertical-protocol.json",ROOT/"vertical-forks.json.gz"
SETTINGS = Path("artifacts/tt75/protocol.json")
RIM = .055
MAX_PREFIX = 125
MODES = ("ordinary-belief","vertical-dense-only")


def seal():
    d=_read(fixed.OUT)
    if not d["exact_native_matches_both"] or not all(x["variants"]["public-optical"]["legal"] and
            not x["variants"]["height-vz-only"]["legal"] for x in d["rows"]):
        raise ValueError("No supported vertical-only localization")
    p=tt.preflight()
    rng=np.random.default_rng(tt.SEED+134)
    arrivals=[]
    for i,c in enumerate(p["roster"]):
        if c["card"]["id"] not in earlier.CHALLENGES:continue
        arrivals.append(dict(index=i,card=dict(c["nearby"],reply_seed=int(rng.integers(1,2**30)))))
    paths=(tt.PLAN,fixed.OUT,SETTINGS,Path(__file__).with_name("tt75_forward_install.py"),
           Path(__file__).with_name("tt75_dense_fit.py"),Path(__file__).with_name("tt91_packed_retina.py"))
    plan=dict(sources={str(p):_hash(p) for p in paths},arrivals=arrivals,
              settings=_read(SETTINGS)["settings"],interior_radius_m=RIM,max_public_prefix_controls=MAX_PREFIX,
              rule="Preassigned changed first far aims reserved since TT129. Original standard 30 Hz input to all trained motor features and the ordinary real-prefix actor. Both candidate generators share the same original proposal roots, 140 regulation proposals, 27 regulation confirmations and one nine-candidate geometry reread. Only the corrected arm uses causally fitted 120 Hz z/vz in the forward twin, not other ball/phase/body channels. Both wait for one coherent fresh in-phase public pair. Accept at most one legal, jitter-supported candidate no farther than 55 mm from blade center in the nominal forecast. Each accepted complete signed-rate tape is issued once at the matched attained physical state, with full CAD guard. No oracle labels choose motion. No fork counts as a full-game outcome.")
    if PLAN.exists() and _read(PLAN)!=plan:raise ValueError("Held aim assignment changed")
    _write(PLAN,plan)


def choose(actor, roots, ref, dense, *, correct):
    engine=actor.engine
    a=engine.twin
    saved=fixed.get(a)
    p,v=a._ball_joint,a._ball_dof
    nominal=np.r_[a.ball.copy(),a.velocity.copy()]
    old_rank=tt.opt.few.rank_paths

    def interior(engine0,paths,ref0,meta):
        candidates,diag=old_rank(engine0,paths,ref0,meta)
        _,y,_,_,legal=tt.school.native(engine0.predict,paths,ref0)
        chosen=[]
        for u,d in candidates:
            ix=d["candidate"]
            radius=None if not legal[ix] else float(y[ix,12])
            keep=radius is not None and radius<=RIM and d["robust"]>0
            chosen.append((u,dict(d,legal=keep,interior_nominal_radius_m=radius,
                original_nominal_legal=d["legal"],post_correction=correct)))
        return chosen,dict(diag,interior_supported=sum(d["legal"] for _,d in chosen),radius_rereads=len(paths))

    try:
        if correct:
            a.data.qpos[p+2]=dense[2]
            a.data.qvel[v+2]=dense[5]
        actual=np.r_[a.ball.copy(),a.velocity.copy()]
        if not np.array_equal(actual[[0,1,3,4]],nominal[[0,1,3,4]]):
            raise ValueError("Non-vertical input changed in the causal twin")
        with patch.object(tt.opt.few,"rank_paths",interior):
            action,_,notes=actor.population.search(engine,actor.geometry,roots,ref,tt.Orbit(0,0),"regulation")
        return dict(causal_pv=actual.tolist(),action=None if action is None else action.tolist(),search=notes)
    finally:
        mj.mj_setState(a.model,a.data,saved,fixed.MODE)


class Nomination(tt.Actor):
    def __init__(self,*args,get_fit,start_optical,**kw):
        super().__init__(*args,**kw)
        self.get_fit,self.start_optical=get_fit,start_optical

    def begin(self):
        super().begin()
        self.decision=None
        self.screen=[]
        self.start_optical()

    def search(self,tick,x,q,ref,base):
        eligible=(self.decision is None and not self.first_paid and -.96<x[1]<-.485 and x[4]<-1.)
        self.capture={} if eligible else None
        try:
            tt.ContinuePlayer.search(self,tick,x,q,ref,base)
        finally:
            captured,self.capture=self.capture,None
        if not eligible or not self.notes or self.notes[-1]["tick"]!=tick or not self.engine.sync():return
        now=tick*self.engine.twin.control_dt
        fit=self.get_fit(now)
        if fit is None:
            self.screen.append(dict(tick=tick,reason="no fresh independent fit")); return
        (pv,spin),est=fit
        if bool(est.bounce is not None)!=bool(self.engine.bounced):
            self.screen.append(dict(tick=tick,reason="public bounce phases disagree")); return
        twin=self.engine.twin
        inherited=np.r_[twin.ball,twin.velocity]
        dz,dv=(pv-inherited)[[2,5]]
        if not np.isfinite(pv).all() or abs(dz)>.025 or abs(dv)>.50:
            self.screen.append(dict(tick=tick,reason="outside sealed vertical correction bounds")); return
        # Stock feature queries and motion roots retain their original 30 Hz input.
        good=sorted(captured.values(),key=lambda q:q[0])[:5]
        roots=tt.opt.stock_anchors(self.raw,self.engine,self.priors.home,x,q,ref,base,[g-ref for _,g in good])
        arms={m:choose(self,roots,ref,pv,correct=(m==MODES[1])) for m in MODES}
        self.decision=dict(tick=tick,legacy_pv=inherited.tolist(),dense_pv=pv.tolist(),
             dense_residual=float(est.residual),bounced=bool(self.engine.bounced),delta_z_m=float(dz),delta_vz_mps=float(dv),
             arms=arms,roots=len(roots))


class PrefixBudget(Exception):
    pass


def run():
    p=tt.preflight(); plan=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in plan["sources"].items()):raise ValueError("Changed causal trial sources")
    d=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d["protocol"]!=_hash(PLAN):raise ValueError("Incorrect held causal receipt")
    original={r["id"]:r for r in tt.stored(tt.REPEAT)["rows"]}
    with tt.school.enabled(),tt.mpc.centered(p["roster"][0]["ready"]):
        for k,item in enumerate(plan["arrivals"][len(d["rows"]):],len(d["rows"])):
            base=p["roster"][item["index"]]; card=item["card"]
            runner=tt.Course(p); a=runner.arena
            n=a.launches
            session=Session(a,runner.rig,runner.camera,plan["settings"])
            cad=tt.mpc.arena(width=64,height=48,detail="cad")
            guard=tt.school.CourtClearance(cad.model,articulated=True)
            holder={}; exchange=a.exchange

            def make(*args,**kw):
                return Nomination(*args,**kw,get_fit=session.fit,start_optical=session.begin)

            def observe_prefix(u,far):
                actor=runner.actors["stock"]
                if actor.decision is not None and not holder:
                    if a.steps!=actor.decision["tick"]:raise ValueError("Lost attained commit state")
                    holder["state"]=tt.school.State(a)
                    # Evaluation only, captured after selection. Never read by Nomination.
                    holder["true_pv"]=np.r_[a.ball,a.velocity].tolist()
                    a._contacts=session.original
                if not holder and a.steps>=MAX_PREFIX:raise PrefixBudget
                return exchange(u,far)

            try:
                stock=None
                with patch.object(tt,"Actor",make),patch.object(a,"exchange",observe_prefix):
                    try:
                        stock=runner.play(base,"stock",tt.Book(),card)
                    except PrefixBudget:
                        pass
                if a.launches!=n+1:raise ValueError("One actual incoming launch required")
                actor=runner.actors["stock"]
                row=dict(id=card["id"],card=card,as_of_public_sensor=session.stats(),
                         initial_windows=actor.screen,one_physical_launch=True)
                if holder:
                    old=original[card["id"]]["arms"]["stock"][0]
                    if tt.incoming(stock,old):raise ValueError("The changed aim did not create a new physical offer")
                    pending=actor.decision; support={}
                    for m in MODES if k%2==0 else reversed(MODES):
                        choice=pending["arms"][m]
                        if choice["action"] is None:
                            support[m]=dict(issued=False)
                            continue
                        u=np.asarray(choice["action"])
                        tape=np.vstack([u,np.zeros((tt.school.T+72-len(u),6))])
                        result=tt.school.physical(a,holder["state"],card,stock,dict(tick=pending["tick"],leg=0),tape,guard)
                        if result.get("unmatched") or result["clearance"]["penetration_samples"]:
                            raise ValueError("No exact matched physical offer or CAD path")
                        support[m]=dict(issued=True,landed=result["landed"],answered=result["answered"],
                            physical_interior=bool(result["actual"] and result["actual"]["radius"]<=RIM),
                            physical=result)
                    row.update(decision=pending,oracle_for_report_only=holder["true_pv"],ordinary_full=stock,branches=support)
                    print(card["id"],pending["tick"],"dz/vz",pending["delta_z_m"],pending["delta_vz_mps"],
                          "ordinary first",stock["first_pay"],[(m,z.get("issued"),z.get("landed"),z.get("physical_interior")) for m,z in support.items()],flush=True)
                else:
                    row.update(no_coherent_pair=True,ordinary_full=stock)
                    print(card["id"],"no coherent paired optical update",actor.screen,flush=True)
                d["rows"].append(row)
                d["complete"]=len(d["rows"])==len(plan["arrivals"])
                _write(OUT,d)
            finally:
                cad.close()
                session.close()
                runner.close()


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("mode",choices=("seal","run"))
    globals()[q.parse_args().mode]()
