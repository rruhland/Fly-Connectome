"""Independently reissue all stock and paired direct held cuts without the near learner."""
from argparse import ArgumentParser
import os
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt568_fixed_lineage as trial, tt462_streak_witness as court
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import contact_observer, guarded, verify_clearance
from .tt4_transfer_trial import _hash, _read, _write


def departure(events, delivered):
    hit = delivered["near_contact"]
    if hit is None:
        return None
    event = next((e for e in events if e["kind"] == "separation" and
                  e["collider"] == "learner_racket" and hit["time"] <= e["time"] < hit["time"]+.08),None)
    if event is None:
        return None
    return dict(contact_s=hit["time"],velocity=event["velocity"],
                impact_offset_m=float(np.linalg.norm(np.array(hit["location"])-hit["racket"])))


def verify(arena, cad, path):
    tape = _read(path)
    card = tape["card"]
    arena.launch(tape["shot"],card=card)
    arena.partner.reset(seed=card["seed"])
    guarded(arena,cad)
    strikes = []
    flight = []
    with contact_observer(arena,strikes):
        for idx,command in enumerate(tape["actions"]):
            _,_,done,cap,_ = arena.exchange(command,trial.S.MP.FAR_COMMAND)
            flight.append([float(arena.data.time), *arena.ball.tolist()])
            if (done or cap) and idx+1 != len(tape["actions"]):
                raise ValueError("Tape extends past native termination")
    events = arena.events
    pl = arena.point_placements()
    if any(digest_json(payload) != digest_json(tape[k]) for k,payload in (("events",events),("placements",pl))):
        raise ValueError("Native replay has different physical events")
    if any(list(trial.S.C.plan.DRAW(card,r["leg"])) != r["target"] for r in pl["requested"]):
        raise ValueError("Different physical opponent request")
    if len(strikes) != sum(e["kind"]=="contact" for e in events) or any(
        (s["side"]==-1) != (s["player"]==court.CARRIAGE) for s in strikes):
        raise ValueError("Unexpected native striking body")
    verify_clearance(arena)
    clear = arena.clearance_result()
    end_state = mujoco.MjData(cad.model)
    end_state.qpos[:] = arena.data.qpos
    lowest = min((d for _,_,d in cad.distances(end_state,horizon=.025)),default=None)
    if clear["penetration_samples"] or (lowest is not None and lowest < -cad.tolerance):
        raise ValueError("CAD clearance failed")
    outcome = trial.R.pair_result(dict(events=events,placements=pl),tape["leg"])
    if outcome != tape["target"]:
        raise ValueError("Target or succeeding legal return changed")
    hit = pl["delivered"][tape["leg"]]["near_contact"]
    end = next(e for e in events if e["time"]>hit["time"] and e["kind"] in ("bounce","net","point"))
    segment = [[hit["time"],*hit["ball"]], *[f for f in flight if hit["time"]<f[0]<end["time"]],
               [end["time"],*end["ball"]]]
    return dict(flight_to_first_obstacle=segment, first_obstacle=end["kind"], id=card["id"], leg=tape["leg"], role=tape["role"], width=card["exposure"],
                source_sha256=_hash(path), actions_sha256=digest_json(tape["actions"]),
                events_sha256=digest_json(events), placements_sha256=digest_json(pl),
                signed_clocks=len(tape["actions"]), outcome=outcome,
                observed_departure=departure(events,pl["delivered"][tape["leg"]]),
                physical_contact_count=len(strikes), cad=clear, terminal_clearance_m=lowest)


def main(core):
    os.sched_setaffinity(0,{core})
    s=trial.S
    ready=_read(s.C.NEAR.source.PLAN)["ready"]
    rows=[]
    with (s.C.speed.fast_court(),court.court(ready) as (arena,cad),s.C.NEAR.local.partner.enabled([]),
          patch.object(s.M.C.core,"draw",s.C.plan.DRAW)):
        for case in range(8,12):
            pair=[verify(arena,cad,trial.ROOT/f"held-{case:02d}-{role}.json.gz") for role in ("stock","paired")]
            if pair[0]["outcome"]["incoming"] != pair[1]["outcome"]["incoming"]:
                raise ValueError("Physical incoming balls differ")
            rows.append(pair)
            print([(r["id"],r["role"],r["outcome"]["legal"],r["outcome"]["next_legal"]) for r in pair],flush=True)
    _write(trial.ROOT/"held-signed-witness.json",dict(protocol_sha256=_hash(trial.PLAN),
           tested_span="Recorded prefix plus actual ending or second scored receipt; partial cut tapes can end mid-point.",
           rows=rows))


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--core",type=int,default=2)
    main(p.parse_args().core)
