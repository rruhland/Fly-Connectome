"""Issue each previously selected early rescue once, without replanning its stroke."""

import argparse
from unittest.mock import patch

import numpy as np

from . import tt129_failed_context as tt
from . import tt129_reopen as early
from .tt4_transfer_trial import _hash, _read, _write

PLAN, OUT = tt.ROOT/"commitment-protocol.json", tt.ROOT/"commitment.json.gz"
WHICH = "reopen-local"


def seal():
    parent=_read(early.PLAN); d=_read(early.OUT)
    if not d["complete"] or d["protocol"]!=_hash(early.PLAN):
        raise ValueError("Expected finished earlier-gate receipt")
    fork=[]
    for r in d["rows"]:
        if r["stage"]!="repeat":continue
        window=r["arms"][WHICH]["exploration"]
        if not window or not window["issued"]:raise ValueError("No established proposal to qualify")
        fork.append(dict(id=r["id"],tick=window["tick"],candidate=window["search"]["decision"],
                         cloud=[b["goals_sha256"] for b in window["search"]["levels"]]))
    if len(fork)!=len(parent["roster"]):raise ValueError("Expected both original practice starts")
    spec=dict(early_protocol=_hash(early.PLAN),earlier_revised=_hash(early.OUT),cases=fork,
         rule="Recreate the exact original camera-visible earlier-gate policy, confirm predecision native tape and chosen forecast, then issue its complete accepted 26-frame regulation direct joint rates once from that identical physical state. No other planner replaces it. Hold references afterward until landing, point end or actual next opponent reply. Compare native physical impact and first landing with public twin forecast; physical fixture and referee unchanged. Qualification only, not a counted training point and no reward is deposited.")
    if PLAN.exists() and _read(PLAN)!=spec:raise ValueError("Changed commitment assignment")
    _write(PLAN,spec)


class AtDecision(Exception):
    pass


def ball_state(a):
    return dict(p=a.ball.copy().tolist(),v=a.velocity.copy().tolist(),spin=a.spin.copy().tolist(),
                joints=a.joints.copy().tolist())


def run():
    p=tt.preflight(); doc=_read(PLAN); prior=_read(early.PLAN); original=_read(early.OUT)
    if doc["early_protocol"]!=_hash(early.PLAN) or doc["earlier_revised"]!=_hash(early.OUT):
        raise ValueError("Earlier accepted motions changed")
    d=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d["protocol"]!=_hash(PLAN):raise ValueError("Changed diagnostic assignment")
    keys=[x["source"]["public"]["key"] for x in prior["roster"]]
    with tt.school.enabled(),tt.mpc.centered(p["roster"][0]["ready"]):
        runner=tt.Course(p)
        cad=tt.mpc.arena(width=64,height=48,detail="cad")
        guard=tt.school.CourtClearance(cad.model,articulated=True)
        try:
            for case in doc["cases"][len(d["rows"]):]:
                current=next(r for r in prior["roster"] if r["id"]==case["id"])
                source=next(r["arms"][WHICH] for r in original["rows"] if r["id"]==case["id"] and r["stage"]=="repeat")
                base=p["roster"][current["case"]]
                card=dict(base["card"],reply_seed=current["reply_seeds"][0])
                a=runner.arena
                frames=[]
                world={}; selected=[]
                native_rank=tt.opt.few.rank_paths
                exchange=a.exchange
                n0=a.launches

                def rank(engine,paths,ref,meta):
                    out,notes=native_rank(engine,paths,ref,meta)
                    selected.append((engine,paths.copy(),ref.copy(),out))
                    return out,notes

                def stop_before_command(u,far):
                    actor=runner.actors[WHICH]
                    w=actor.window
                    if w is not None and w["issued"]:
                        if (a.steps!=case["tick"] or frames!=source["actions"][:case["tick"]]
                                or w["search"]["decision"]!=case["candidate"]
                                or [s["goals_sha256"] for s in w["search"]["levels"]]!=case["cloud"]
                                or len(selected)!=1):
                            raise ValueError("Predecision body/forecast did not repeat exactly")
                        world["snapshot"]=tt.school.State(a)
                        world["observed_first_command"]=u.copy()
                        world["actor_window"]=w
                        raise AtDecision
                    frames.append(np.asarray(u).tolist())
                    return exchange(u,far)

                with patch.object(a,"exchange",stop_before_command),patch.object(tt.opt.few,"rank_paths",rank):
                    try:
                        runner.play(base,WHICH,tt.Book(),card,reopen=early.Trigger(keys))
                    except AtDecision:
                        pass
                if not world or a.launches!=n0+1:raise ValueError("No unique selected physical branch")
                engine,paths,ref,outs=selected[0]
                index=case["candidate"]["candidate"]
                action=next(command for command,note in outs if note==case["candidate"])
                if action.shape!=(tt.school.H,6) or np.max(np.abs(action))>.80000001:
                    raise ValueError("Direct regulated action tape is out of bounds")
                difference=float(np.max(np.abs(action[0]-world["observed_first_command"])))
                if difference>1e-9:raise ValueError("The recreated issued motion differs at its first control")
                predictions,state=[],{}
                state["physical"]=ball_state(a)
                state["public_twin"]=ball_state(engine.twin)
                steps=tt.school.T+72
                goals=ref+np.pad(paths[index:index+1],((0,0),(0,tt.school.T-tt.school.H),(0,0)),mode="edge")
                # This single twin re-read does not choose or change an action.
                feedback=np.zeros((1,9)); point=np.zeros((1,19))
                rates, values=engine.predict.trajectories(goals,tt.school.AIM,(tt.school.H+1)*tt.mpc.DT,
                                                        feedback=feedback,approaches=point)
                if not np.array_equal(rates[0,:tt.school.H],action) or not np.isfinite(values[0,0]):
                    raise ValueError("Replay of the selected nominal teacher changed")
                predictions.append(dict(contact_s=float(values[0,1]),landing_s=float(values[0,2]),
                    landing_xy_m=values[0,3:5].tolist(),contact_radius_m=float(values[0,12]),
                    contact_ball_xyz_m=point[0,1:4].tolist(),ball_post_xyz_mps=feedback[0,2:5].tolist()))
                full=np.vstack([action,np.zeros((steps-len(action),6))])
                fit=tt.school.physical(a,world["snapshot"],card,source,dict(tick=case["tick"],leg=0),full,guard)
                if fit.get("unmatched") or fit["clearance"]["penetration_samples"]:
                    raise ValueError("Unmatched or uncleared physical diagnostic")
                item=dict(id=case["id"],tick=case["tick"],prefix_actions=len(frames),
                    direct_motion=action.tolist(),actual=fit,nominal=predictions[0],start_state=state,
                    first_encoder_command_difference=difference,
                    issued_nominal_controls=min(len(fit["controls"]),len(action)),
                    original_replanned_landed=source["first_pay"],one_actual_launch=True)
                d["rows"].append(item)
                _write(OUT,d)
                print(case["id"],"committed",item["issued_nominal_controls"],"hit",bool(fit["actual"]),
                      "landed",fit["landed"],"answered",fit["answered"],"expected-hit",predictions[0]["contact_s"],flush=True)
            d["complete"]=True
            _write(OUT,d)
        finally:
            cad.close()
            runner.close()


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("mode",choices=("seal","run"))
    globals()[q.parse_args().mode]()
