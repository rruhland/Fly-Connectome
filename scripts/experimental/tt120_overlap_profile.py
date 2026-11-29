"""Screen exact short-to-long rollout overlap and attribute existing training CPU."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt118_issued_prefix as fork
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import state_key

mpc, school, course, season = fork.mpc, fork.school, fork.course, fork.season
ROOT = Path("artifacts/tt120_rollout_continuation")
SOURCE = Path("artifacts/tt54_exact_speed/combined.json.gz")
IDS = (8056, 8544, 9550, 8831)


class Probe:
    def __init__(self, rollout):
        self.rollout, self.original = rollout, rollout.trajectories
        self.starts = {}
        self.rows = []

    def __call__(self, goals, target, cutoff, *, feedback=None, traces=None):
        n,h = goals.shape[:2]
        key = state_key(self.rollout, target, cutoff)
        track = traces if traces is not None else np.full((n,h,17), np.nan)
        begin = process_time()
        rates, outcome = self.original(goals, target, cutoff, feedback=feedback, traces=track)
        cpu = process_time() - begin
        reached = np.sum(np.isfinite(track[:, :, 0]), axis=1)
        matching = []
        for i,g in enumerate(goals):
            nominal = g[:mpc.HORIZON].tobytes()
            if h == mpc.HORIZON:
                self.starts[key, nominal] = int(reached[i])
            elif (key, nominal) in self.starts:
                before = self.starts[key, nominal]
                if min(reached[i], mpc.HORIZON) != before:
                    raise ValueError("Long trial and short prefix disagree on paid frames")
                matching.append(dict(candidate=i, frames=int(before), terminated_early=bool(before<mpc.HORIZON)))
        self.rows.append(dict(n=n,h=h,frame_steps=int(reached.sum()), cpu_s=cpu,
                              exact_short_parents=matching, legal=int(np.isfinite(outcome[:,0]).sum())))
        return rates, outcome


def historic():
    trace = _read(SOURCE)
    short_measures = Path("artifacts/tt109_checkpoint_efficiency/README.md")
    paid_source = Path("artifacts/tt46_season/learning.json.gz")
    paid = _read(paid_source)
    return dict(source=_hash(SOURCE), writer_receipt=_hash(short_measures),
                whole_season_source=_hash(paid_source), whole_season_games=len(paid["rows"]),
                whole_season_paid_play_cpu_s=sum(x["runtime_cpu_s"] for x in paid["rows"]),
                paired_sample=[dict(release=r["id"], arms={k:dict(cpu_s=v["cpu_without_pixel_audit_s"],
                     wall_s=v["wall_s"], components=v["cpu"]) for k,v in r["arms"].items()}) for r in trace["pairs"]])


def run(verify=False):
    cases = [r for r in _read(fork.PLAN)["cases"] if r["id"] in IDS]
    docs = {}
    carry = _read(season.CARRY)
    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with np.load(mpc.BANK) as bank:
        raw = mpc.DeepField(bank, "local")
    with school.enabled():
        rows = []
        for case in cases:
            s = case["source"]
            if s not in docs:
                docs[s] = fork.earlier.source(Path(s))
            doc = docs[s]
            row, card = doc["rows"][case["i"]], doc["cards"][case["i"]]
            tick, ready = case["tick"], np.asarray(doc["ready"])
            with mpc.centered(ready):
                a = mpc.arena()
                cam, rig, *_ = mpc.resources(a)
                with patch.object(mpc, "Fragments", lambda b,e:fork.Carried(b,e,practice=[course.PRACTICE],held=set())):
                    actor = season.Player(mpc.BANK,raw,coverage=rank,variant="elastic",budget=28)
                try:
                    course.resume(actor, season.CARRY.with_suffix("").with_suffix(".npz"),carry)
                    actor.begin()
                    eye,x,q,ref,_,encoder,history = school.observed_prefix(a,cam,rig,card,row,tick,a._arm_ids[1][2])
                    if x is None or encoder is None or x[4]>=-.9:
                        raise ValueError("No saved causal public estimate")
                    fork.warm(actor,a,raw,ready,rig,history,eye,tick,q,ref,row)
                    drive,conf = raw.get(x,q)
                    base = ready if drive is None else ready+conf*(drive-ready)
                    if verify:
                        from .tt120_native_continuation import ContinueRollout
                        audit = ContinueRollout(actor.engine.predict,audit=True)
                        try:
                            with audit.search():
                                actor.search(tick,x,q,ref,base)
                            rows.append(dict(id=case["id"],cached=audit.saved,matched=audit.hits,
                                             candidate_rows_bit_exact=audit.audited,data_slots=audit.allocated(audit.pool),
                                             model_narena=actor.engine.predict.model.narena,
                                             model_integrator=int(actor.engine.predict.model.opt.integrator),
                                             pool_bytes=audit.memory(audit.pool)))
                            print(rows[-1],flush=True)
                        finally:
                            audit.close()
                    else:
                        capture = Probe(actor.engine.predict)
                        with patch.object(actor.engine.predict,"trajectories",capture):
                            actor.search(tick,x,q,ref,base)
                        rows.append(dict(id=case["id"],case=case,search=actor.notes[-1],batches=capture.rows))
                        print(case["id"],[(b["h"],b["n"],len(b["exact_short_parents"]),sum(m["terminated_early"] for m in b["exact_short_parents"])) for b in capture.rows],flush=True)
                finally:
                    actor.close()
                    cam.renderer._gl_context.make_current()
                    cam.close()
                    a.close()
    if verify:
        _write(ROOT / "raw-parity.json",dict(source=_hash(fork.PLAN), rows=rows))
        return
    batches = [b for r in rows for b in r["batches"]]
    followed = [p for b in batches for p in b["exact_short_parents"]]
    combined = Counter(frame_steps=sum(b["frame_steps"] for b in batches),native_cpu_s=sum(b["cpu_s"] for b in batches),
                       long_trials=sum(b["n"] for b in batches if b["h"]>mpc.HORIZON), exact_follow_ons=len(followed),
                       exact_terminal_copies=sum(p["terminated_early"] for p in followed),
                       matching_frames=sum(p["frames"] for p in followed),
                       terminal_frames=sum(p["frames"] for p in followed if p["terminated_early"]))
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(ROOT / "screen.json",dict(source=_hash(fork.PLAN),historical=historic(),rows=rows,pooled=dict(combined)))
    print(dict(combined),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    run(p.parse_args().verify)
