"""Fit direct joint feedback using the observed flight margin of completed demonstrations."""
import argparse
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata

from . import tt503_factored_servo as servo
from . import tt507_paid_phase_course as course
from . import tt510_court_runtime as speed
from . import tt462_streak_witness as audit
from .tt29_rally_physics import NET_TOP, TABLE_TOP
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt514_flight_margin")
MODEL = ROOT / "weights.npz"
PLAN = ROOT / "protocol.json"
match = course.match


def observed_margin(rows, offered, awarded):
    """Estimate net and table-edge clearance from ordinary stereo, using the known table dimensions."""
    packet = [(r["t"], np.asarray(r["x"])) for r in rows[offered:awarded+3]
              if r["t"] % 2 == 0 and r["x"] is not None and r["x"][4] > .9]
    crossings = []
    for (t, a), (u, b) in zip(packet, packet[1:]):
        if u - t <= 4 and a[1] <= 0 < b[1]:
            crossings.append(a[2] - a[1]*(b[2]-a[2])/(b[1]-a[1]))
    if not crossings:
        return None
    landing = [(abs(t-awarded), x) for t, x in packet
               if abs(t-awarded) <= 3 and x[1] > 0 and abs(x[2]-TABLE_TOP) < .15]
    if not landing:
        return None
    _, x = min(landing, key=lambda v:v[0])
    return float(min(crossings[-1] - NET_TOP, .7625-abs(x[0]), 1.37-x[1], x[1]))


def fit():
    ROOT.mkdir(exist_ok=True)
    plan = servo.seal()
    with np.load(servo.WEIGHTS) as z:
        ages = z["ages"]
    offsets = []; labels = []; start = 0
    for file in plan["demos"]:
        game = _read(Path(file))["record"]
        rows = game["public_demonstration"]
        begin = 0; offer = None
        for e in game["events"]:
            if e["kind"] != "legal_return":
                continue
            end = e["step"]
            if e["side"] == -1:
                offer = end
            else:
                if offer is not None:
                    val = observed_margin(rows, offer, end)
                    labels.append(val)
                    offsets.append((start+begin, start+end+1))
                begin = end+1
                offer = None
        # Failed and unresolved endings supply no winning flight label.
        start += len(rows)
    if start != len(ages):
        raise ValueError("Demonstration controls misaligned")
    valid = [x for x in labels if x is not None]
    ranks = iter((rankdata(valid)-.5)/len(valid))
    weights = np.ones(start)
    for (a,b), margin in zip(offsets, labels, strict=True):
        if margin is not None:
            weights[a:b] = 4.**(2*next(ranks)-1)
    np.savez_compressed(MODEL, weights=weights[ages>=0].astype(np.float64))
    _write(ROOT/"training.json", dict(legal=len(labels), camera_margins=len(valid),
           metres_p10_p50_p90=np.percentile(valid,[10,50,90]).tolist(),
           weighted_decision_clocks=int(np.sum((weights!=1)&(ages>=0)))))


@lru_cache(maxsize=1)
def weight_heads():
    with np.load(MODEL) as z, np.load(servo.WEIGHTS) as a:
        w=z["weights"]; arms=a["ages"]; arms=arms[arms>=0]
        return [w[arms==age] for age in range(5)]


class Player(servo.Player):
    def __init__(self, role):
        super().__init__(role)
        self.quality = {id(self.heads[i][0]): w for i,w in enumerate(weight_heads())}

    def adjustment(self, key):
        dist, near = self.tree.query(key, k=60, eps=.05)
        delta = self.targets[near]
        if dist[0] < 1e-5:
            return delta[0]
        weight = self.quality[id(self.tree)][near] / np.maximum(dist,.05)**2
        weight /= weight.sum()
        offset = self.keys[near]-key
        center, mean = weight@offset, weight@delta
        z = offset-center
        gram = z.T@(weight[:,None]*z)
        gram.flat[::len(gram)+1] += .035
        tangent = np.linalg.solve(gram,z.T@(weight[:,None]*(delta-mean)))
        return np.clip(mean-center@tangent,delta.min(0),delta.max(0))


def seal():
    spec = dict(weights=_hash(MODEL), teacher=_hash(servo.PLAN), baseline=_hash(servo.WEIGHTS),
                runner=_hash(Path(__file__)), roster=_hash(course.PLAN), indices=list(range(16)),
                design="Use all 16 existing TT507 assigned starts and the original TT503 tapes. Known development "
                       "panel, never a fresh qualification. Weight fully observed legal demonstrations by within-corpus "
                       "rank of the minimum visible net and table-edge margin, bottom/top .25/4. Missing labels neutral. "
                       "No other calibration, one local regression, same original camera, direct joints and scoring. "
                       "Advance only if median, opening survival and overall rewards warrant a new independent panel.")
    if PLAN.exists() and _read(PLAN)!=spec:
        raise ValueError("Protocol or trained data changed")
    _write(PLAN,spec)
    return spec


def play(stream, actor, plan):
    output=dict(complete=False,returns=0,points=[])
    while not output["complete"]:
        ordinal=len(output["points"]); card,shot=match.serve(plan,stream,ordinal)
        b=servo.base
        with patch.object(b.source,"far",b.local.partner), patch.object(b.local.court.actor,"Player",actor):
            r=b.local.court.native(card,shot,"phased")["record"]
        count=match.PointCounter(output["returns"]); count.observe(r["events"])
        score=count.finish(); native=audit.native_stats(r["events"])
        check=audit.update_count(output["returns"],native)
        if check["closing"]!=score["closing_count"] or check["reason"]!=score["reason"]:
            raise ValueError("Inconsistent referee tally")
        output["points"].append(dict(point_index=ordinal,card=card,shot=shot,actions=r["actions"],
                                     placements=r["placements"],events=r["events"],**score))
        output.update(complete=score["reason"]=="arm_fault",returns=score["closing_count"])
        match.verify_stream(output,plan,stream)
        if score["reason"]=="timeout":
            raise RuntimeError("Unresolved streak")
    return output


def run(core):
    spec=seal(); plan=course.seal()
    with speed.fast_court():
        servo.base.source.motor.worker([core])
        sentinel=play(0,servo.Player,plan)
        old=_read(course.ROOT/"transfer"/"new-00-original.json.gz")
        if digest_json(sentinel["points"])!=digest_json(old["points"]):
            raise ValueError("Direct court differs from its existing signed native receipt")
        for i in spec["indices"]:
            dest=ROOT/f"streak-{i:02d}.json.gz"
            if dest.exists():
                r=_read(dest)
                if r["plan"]!=_hash(PLAN) or not r["complete"]:
                    raise ValueError("Unexpected partial trial")
                match.verify_stream(r,plan,i)
                continue
            t=process_time(); r=play(i,Player,plan)
            r.update(plan=_hash(PLAN),cpu=process_time()-t);_write(dest,r)
            print(i,r["returns"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["fit","run"])
    parser.add_argument("--core",type=int,default=0)
    args=parser.parse_args()
    if args.action=="fit":fit()
    else:run(args.core)
