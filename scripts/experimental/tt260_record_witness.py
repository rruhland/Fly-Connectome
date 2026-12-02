"""Independently replay TT260's complete 120/120 point and measure every legal incoming."""
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt258_receive_contract as phys, tt260_reachable_transfer as t
from .tt29_arm_clearance import ArmClearance
from .tt31_contacts import record
from .tt4_transfer_trial import _hash, _write
from .tt54_training_speedups import enabled

RAW=Path("/tmp/tt260-record-13905-checked.json.gz")
RECORD=t.ROOT/"record-13905.json.gz"
SUMMARY=t.ROOT/"record-13905-summary.json"
ID=13905
AGE="age0"


def execute():
    p,docs=t.documents()
    d=docs[AGE]
    c=d["cards"][0]
    r=d["rows"][0]
    if c["id"]!=ID or r["tt243"]["stop"]!="return_cap":
        raise ValueError("Not the prospectively assigned native record")
    target=r["score"]
    if [x["side"] for x in target["shots"]]!=[-1,1]*120 or target["returns"]!=240:
        raise ValueError("Need 120 consecutive physically legal replies per side")
    clock=perf_counter()
    cpu=process_time()
    legal_paths=defaultdict(list)
    with (enabled(cameras=False),t.bench.centered(d["ready"]),
          closing(t.opp.arena()) as world,closing(t.opp.arena(detail="cad")) as cad):
        world.launch(r["shot"],card=c)
        world.partner.reset(seed=c["seed"])
        guard=ArmClearance(cad.model,tolerance=0.)
        shadow=mujoco.MjData(cad.model)
        world.sample_clearance(True)
        world._cad_reader=guard,shadow
        original=world._contacts
        def capture(incoming):
            before=world._last_hitter==-1 and world._received_bounce
            j=world.rival_returns
            original(incoming)
            after=world._last_hitter==-1 and world._received_bounce
            if before or after:
                key=j if before else world.rival_returns
                legal_paths[key].append(np.r_[world.data.time,world.ball,world.velocity,world.spin])
        with patch.object(world,"_contacts",capture):
            hits=record(world,r,opening_side=1)
        duration=float(world.data.time)
        event_hash=t.digest_json(world.events)
        placement=t.digest_json(world.point_placements())
        reread=t.audit(world.events,opening_side=1)
        clear=world.clearance_result()
        samples=int(round(duration/world.model.opt.timestep))
        checks=dict(launches=world.launches, score_hash=t.digest_json(reread),
                    expected_score_hash=t.digest_json(r["score"]), events=event_hash,
                    expected_events=r["tt243"]["event_sha256"], physical_placement=placement,
                    expected_placement=t.digest_json(r["placements"]), samples=clear["samples"],
                    expected_samples=samples, paths=len(legal_paths), duration=duration,
                    expected_duration=r["tt243"]["native_game_s"])
        if (world.launches!=1 or checks["score_hash"]!=checks["expected_score_hash"]
                or event_hash!=r["tt243"]["event_sha256"]
                or placement!=checks["expected_placement"] or clear["samples"]!=samples
                or len(legal_paths)!=120 or abs(duration-r["tt243"]["native_game_s"])>1e-9):
            raise ValueError(f"Native replay verification mismatch {checks}")
        print("TT260 exact native plus CAD passed", checks, clear, flush=True)
        _write(RAW,dict(checked=checks,clearance=clear,
                        paths=[np.asarray(legal_paths[j+1]).tolist() for j in range(120)]))
        geometry=phys.StockReach(world.model)
        a=t.opp.load_atlas()
        paths=[]
        for j,o in enumerate(r["placements"]["delivered"]):
            path=np.asarray(legal_paths[j+1])
            if not (o["leg"]==j and o["near_landed"] and o["near_contact"]
                    and abs(path[0,0]-o["near_bounce"]["time"])<1e-8
                    and np.allclose(path[0,1:4],o["near_bounce"]["ball"],atol=1e-8,rtol=0.)
                    and abs(path[-1,0]-o["near_contact"]["time"])<1e-8):
                raise ValueError("A captured actual full flight differs from its fixed native endpoints")
            pre=path[path[:,0]<o["near_contact"]["time"]-1e-9]
            paths.append(pre if len(pre) else path[:1])
        receipts=phys.classify(paths,r,geometry,a.screen,atlas_path=True,receiving_goals=True)
    zones=Counter()
    unmeasured=0
    for item in receipts:
        obs=item["measure"]
        if obs is None:
            unmeasured+=1
            name="touched_before_plane"
        else:
            x,z=obs[:2]
            band="left" if x<-.09 else "right" if x>.09 else "center"
            height="below_1.00" if z<1.00 else "1.00_to_1.08" if z<1.08 else "at_least_1.08"
            name=f"{band}/{height}"
        item["depth_sector"]=name
        zones[name]+=1
    request_count=len(r["placements"]["requested"])
    categories=Counter()
    for request in phys.attempts(r):
        k=request["kind"] if request["leg"]<120 else "last_return_cutoff_before_next_opponent_reply"
        categories[k]+=1
    crossing=dict(actual_incoming=len(receipts),measured_plane_m=phys.PLANE,sector_counts=dict(zones),
                  before_plane_touches=unmeasured,atlas_phase_crossings=sum(d["atlas_supported"] for d in receipts),
                  atlas_geometry_crossings=sum(d["atlas_geometry"] is not None for d in receipts),
                  touched_before_any_certified_crossing=sum(not d["atlas_supported"] for d in receipts),
                  proposed_supported=sum(d["planned_atlas"] for d in receipts),
                  requested=request_count,request_categories=dict(categories),
                  untouchable_whole_paths=sum(d["geometry"]["swept_min_gap_m"]>0 for d in receipts))
    shared=dict(protocol=_hash(t.PLAN),corrected_atlas=p["opponent"]["atlas"],id=ID,age=AGE,
                receipt_digest=t.digest_json([c,r]),event_hash=event_hash,placement_hash=placement,
                arm=reread["learner"],opponent=reread["opponent"],alternating=reread["returns"],
                stop="return_cap",one_native_launch=True,record_window_continuous=True,
                simulation_s=duration,cpu_s_original=r["runtime_cpu_s"],
                replay_cpu_s=process_time()-cpu,replay_wall_s=perf_counter()-clock,
                control_steps=len(r["actions"]),clearance=clear,crossing=crossing,
                online_updates=False,bank=r["tt260"])
    _write(RECORD,dict(**shared,shot=r["shot"],card=c,paths=receipts,blade_contacts=hits,
                       positions_columns="time x y z vx vy vz spin_x spin_y spin_z".split()))
    _write(SUMMARY,shared)
    print("TT260 exact record",shared,flush=True)


if __name__=="__main__":
    execute()
