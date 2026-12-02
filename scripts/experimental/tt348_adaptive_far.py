"""Let the physical opponent adjust a prospective high shot using its measured trial flight."""
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt304_high_arc as prior
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt348_adaptive_far")
PLAN = ROOT / "protocol.json"
STOCK = prior.stock


@lru_cache(maxsize=1)
def donors():
    raw = _read(prior.DIAG)["previous_five_real_high_arrivals"]
    return [(np.asarray(s["outgoing"]["ball"]), np.asarray(s["outgoing"]["velocity"]),
             np.asarray(s["actual_witness"]), s["actual_bounce_age_s"]) for s in raw]


def seed_strokes(window, target):
    p, v = window[1:4], window[4:7]
    options = []
    for start, launch, reached, rebound_time in donors():
        effective_time = (reached[2] - start[1]) / launch[1]
        desired = launch.copy()
        desired[:2] += (target[:2] - reached[1:3] - p[:2] + start[:2]) / effective_time
        desired[2] += (start[2] - p[2]) / rebound_time
        impulse = desired - v
        normal = impulse / np.linalg.norm(impulse)
        options.append([np.arctan2(normal[0], -normal[1]), np.arcsin(normal[2]),
                        np.clip(v @ normal + np.linalg.norm(impulse) / 1.82, -1.85, 2.76), .7])
    return options


def trial_batch(partner, windows, candidates):
    idx, pose = zip(*candidates, strict=True)
    rows = windows[list(idx)]
    yaw, pitch, speed, brush = np.asarray(pose).T
    normal = np.stack([np.sin(yaw)*np.cos(pitch), -np.cos(yaw)*np.cos(pitch), np.sin(pitch)], axis=1)
    up = np.stack([-np.sin(yaw)*np.sin(pitch), np.cos(yaw)*np.sin(pitch), np.cos(pitch)], axis=1)
    drive = speed[:, None]*normal + brush[:, None]*up
    outputs = partner.impact.solve(rows, normal, drive)
    return rows, drive, outputs


def high_plan(partner, target, position, velocity, now, *, short_ball=False):
    a = partner.arena
    incident = partner.flight.path(a.ball, a.velocity, a.spin, -1, bounced=a._received_bounce, horizon=.95)
    floor, height = (.23, .84) if short_ball else (.51, .86)
    mask = ((incident[:,0] >= .12) & (incident[:,2] > floor) &
            (incident[:,2] < a.table_half_length+.35) & (np.abs(incident[:,1]) < .81) &
            (incident[:,3] > height) & (incident[:,3] < 1.58))
    options = incident[mask]
    note = dict(windows=len(options), verified=0)
    if not len(options):
        return None, note
    select = np.linspace(0, len(options)-1, min(7,len(options))).round().astype(int)
    windows = options[select]
    candidates = [(j, command) for j,w in enumerate(windows) for command in seed_strokes(w,target)]
    rng = np.random.default_rng(np.asarray(target, dtype=np.float64).view(np.uint32))
    trajectory = prior.mechanics._short_trajectory if short_ball else prior.mechanics._trajectory
    best = {}
    records = []
    cell = tuple(map(int,partner.requests[-1]["sector"][5:].split(",")))
    _, centers, _, _, _ = STOCK.atlas().all[cell]
    for generation in range(6):
        rows, drive, (pos, vel, spin, blade, quat) = trial_batch(partner,windows,candidates)
        for i,(j,u) in enumerate(candidates):
            stroke = trajectory(now, rows[i,0], position, velocity, blade[i], drive[i], quat[i], target)
            if (stroke is None or not prior.mechanics._clears_table(stroke,a.table_half_length,a.table_half_width)
                    or (short_ball and min(stroke.center[1],stroke.center[1]+.083*stroke.velocity[1])<.10)):
                continue
            depart = pos[i],vel[i],spin[i]
            if partner.verify_approach or short_ball:
                start = np.searchsorted(incident[:,0],stroke.eta-.035)
                depart = partner.impact.verify_approach(incident[start],stroke)
                if depart is None:
                    continue
            path = partner.flight.outgoing(*depart,-1.85)
            if not len(path):
                continue
            cost_at = np.linalg.norm((path[:,1:4]-target[:3])*[1.,1.,1.4],axis=1)
            k = np.argmin(cost_at)
            witness_distance = np.linalg.norm(centers-path[k,1:4],axis=1).min()
            loss = float(cost_at[k]+.6*witness_distance+.008*abs(path[k,5]+target[3]))
            item = (loss,j,u,stroke,depart,rows[i].copy())
            if j not in best or loss < best[j][0]:
                best[j] = item
            records.append(item)
        if not best:
            break
        # Retain separate strike times. Mutate yaw, pitch, normal drive and tangential drive.
        scale = np.array([.055,.095,.44,.38]) * (.77**generation)
        candidates = []
        for j,item in best.items():
            mutation = np.clip(item[2]+rng.standard_normal((10,4))*scale,
                               [-1.25,-1.20,-1.85,0.], [1.25,1.20,2.76,1.60])
            candidates.extend((j,u) for u in mutation)
    # Only fully verified native first bounces and the independent timing/approach patch can commit.
    for loss,j,u,stroke,depart,row in sorted(records,key=lambda r:r[0])[:18]:
        note["verified"]+=1
        if not len(partner._outgoing(*depart, min(-1.34,target[1]-.08))):
            continue
        proof=partner.qualified[-1][2]
        note.update(eta_s=float(stroke.eta),strike_xyz=row[1:4].tolist(),
                    blade_velocity=stroke.velocity.tolist(),expected_receive=proof["state"][1:7],
                    predicted_departure=depart[1].tolist(),predicted_departure_spin=depart[2].tolist())
        break
    else:
        stroke=None
    partner.attempts.append(dict(option=list(cell),native_paths=len(records),
                                 best_m=min((x[0] for x in records),default=None),
                                 verified=note["verified"],accepted=stroke is not None))
    return stroke,note


class Opponent(STOCK.CellPartner):
    def _plan(self,*args,**kwargs):
        def solve(receiver,*args,**kwargs):
            if receiver is self and prior.high_option(self.requests[-1]["sector"]):
                return high_plan(receiver,*args,**kwargs)
            return prior.BASE(receiver,*args,**kwargs)
        with patch.object(prior.mechanics.PracticePartner,"_plan",solve):
            return super()._plan(*args,**kwargs)


def run():
    parent = _read(prior.PLAN)
    highs = [c for c in parent["cards"] if c["atlas_stratum"]=="high_new"][:4]
    control = next(c for c in parent["cards"] if c["atlas_stratum"]!="high_new")
    cards=highs+[control]
    inputs = [prior.PLAN,prior.TAPES,prior.DIAG,Path(__file__)]
    plan=dict(cards=cards,inputs={str(f):_hash(f) for f in inputs},method="First four known high assignments and first moderate control, in docket order. Stock first-strike state and independent targets identical. Search separate feasible far-strike clocks, calibrating signed face and drive parameters to native postbounce error. Both stock and alternative require the existing cell, phase, approach and legal bounce certificate before physical strike. All legal feeds and all failures counted. This is opponent commissioning, no learner.")
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=plan:
        raise ValueError("The assignment or controller changed")
    _write(PLAN,plan)
    baseline={r["card"]["id"]:r["stock"] for r in _read(prior.TAPES)["pairs"]}
    results=[]
    with prior.centered(parent["ready"]),closing(STOCK.arena()) as arena:
        arena.partner=Opponent(arena,fallback=True)
        for c in cards:
            ident=c["id"]; f=ROOT / f"{ident}.json.gz"
            if not f.exists():
                arena.partner.attempts=[]
                with patch.object(prior.mechanics,"_flight_approx",prior.rank.approximate):
                    actual=prior.station.play(arena,c,parent["shots"][str(ident)])
                _write(f,dict(protocol=_hash(PLAN),point=actual,attempts=arena.partner.attempts))
            stored=_read(f);assert stored["protocol"]==_hash(PLAN)
            roles=[prior.old.first_receipt(point) for point in (baseline[ident],stored["point"])]
            lhs,rhs=[p["requests"][0] for p in roles]
            if any(lhs[k]!=rhs[k] for k in ("time_s","observed_ball","observed_incoming","observed_spin","carriage","portfolio")):
                raise ValueError("Underlying far feed or assignment changed")
            results.append(dict(id=ident,source=_hash(f),roles=[{k:p[k] for k in (
                "eligible_legal_feed","legal_delivery","first_fallback","high_native_exact",
                "other_high_native","actual_events_sha256","reason")} for p in roles],
                attempts=stored["attempts"],cpu_s=stored["point"]["cpu_s"]))
            print(ident,[bool(p["high_native_exact"]) for p in roles],len(stored["attempts"]),flush=True)
    _write(ROOT/"results.json",dict(plan=_hash(PLAN),cases=results))


if __name__=="__main__":
    run()
