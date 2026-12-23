"""How often did motor learning change a saved proposal? Offline PAN replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_recall import snapshot
from .practice import CL694, Replay, replay_record


def compare(model,data,mode):
    """Condition an independent readout on the recorded stream and actual ACKs.

    Freeze the table or resumed coefficients, or learn from a fresh table start.
    With per-drop evidence, the initial mixture is the table fit even
    when a large pool of completed movements has been restored.
    The simulated command generator has its own internal reference history.
    Future inputs stay fixed even after a proposed movement differs.
    """
    if mode not in ("table","start","fresh"):
        raise ValueError("Unknown comparison")
    if mode=="fresh":
        data = data.copy()
        data.pop("initial_memory",None)
    trial = Replay(model,data)
    if trial.drop.role not in ("pan","sweep"):
        raise ValueError("Expected PAN or SWEEP practice")
    learner = trial.drop.learner
    locked = snapshot(learner) if mode=="start" else learner.prior.copy()
    # Only even horizons have evidence at this encoder rate. Interpolation
    # can modify its temporary array, so always return a separate copy.
    def frozen(h):
        return learner.original(h) if h%2 else locked[h//2-1].copy()
    if mode!="fresh":
        learner.model.coefficient = frozen
    differences = []
    for i,row in enumerate(data["exchanges"]):
        q,ref = np.asarray(row["q"][:5]),np.asarray(row["ref"][:5])
        trial.session.last = row["sampled"]
        if "verified_gap" in row:
            trial.resume_verified(row)
        trial.observe(2*i,q,ref)
        proposal = trial.choose(q,ref)
        trial.acknowledge(np.asarray(row["issued"][:5]))
        if trial.active is None:
            continue
        delta = np.degrees((proposal-row["request"])*trial.stride)
        differences.append((1000*(row["sampled"]-trial.active),float(max(abs(delta)))))
    changed = [t for t,d in differences if d>=360/4095]
    return dict(active=len(differences),count=len(changed),
                first_ms=round(changed[0],2) if changed else None,
                peak_deg=round(max((d for _,d in differences),default=0.),5))


def audit(model,path):
    # Validate the actual decisions before running either alternative. Keep
    # all readouts on the same bytes even if another drop is being saved.
    data = Path(path).read_bytes()
    verified = replay_record(model,json.loads(data))
    record = json.loads(data)
    return dict(exchanges=verified["verified"],demo=verified["demo"],
                starting_updates=record["summary"].get("starting_updates",0),
                updates=record["summary"]["updates"],
                versus_table=compare(model,record,"table"),
                versus_start=compare(model,record,"start"),
                versus_fresh=compare(model,record,"fresh"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths",nargs="+",type=Path)
    args = parser.parse_args()
    model = CL694()
    for path in args.paths:
        print(json.dumps(audit(model,path),allow_nan=False))


if __name__=="__main__":
    main()
