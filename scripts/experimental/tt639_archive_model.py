"""Reconstruct a training-only nominal continuation from archived public vectors."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from types import SimpleNamespace
import numpy as np

from . import tt638_ordinary_takeover as archive
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt639_archive_model")
PLAN = ROOT/"protocol.json"
teacher = archive.teacher
nominal = archive.T.T.D.nominal
WARMUP = 24
DELAY = 10


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = archive.check()
    summary = archive.ROOT/"summary.json"
    assert _read(summary)["decision"]=="later"
    paths = [Path(__file__),archive.PLAN,summary,Path(nominal.__file__),Path(teacher.__file__),
             Path("scripts/experimental/tt37_optical_clinic.py"),Path("scripts/experimental/tt29_vision_twin.py"),
             *sorted(archive.ROOT.glob("game-*.json.gz"))]
    _write(PLAN,dict(games=p["games"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="At +10 replay 24 earlier reference and joint observations into an isolated nominal body. "
               "Use the archived public ball vector at that clock without access to spin or true contact state. "
               "Compare the signed demonstration continuation and the signed cross-fitted pupil continuation "
               "in the same nominal simulation. Labels are actual native TT638 outcomes. Never an inference input.",
        gate="Require at least 12/15 failed student continuations correctly ordered below the teacher by cost, "
             "at least 85 percent balanced student accuracy, >=55/62 teacher legal and less than one tenth of "
             "TT638 collection cost for reconstruction and scoring, excluding process setup and file reads. "
             "Only then try large-scale cost-sensitive movement training."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    archive.check()
    return p


def load_state(coach,obs,t):
    """Use the recorded estimate as-is. Never borrow the hidden ball spin or teacher's simulated body."""
    engine = coach.engine
    coach.begin()
    assert t>=WARMUP
    for j in range(WARMUP+1):
        row = obs[t-WARMUP+j]
        q,ref = np.array(row["q"]),np.array(row["ref"])
        packet = None if row["x"] is None else np.array(row["x"])
        latest = None
        if packet is not None:
            latest = SimpleNamespace(time=j*engine.twin.control_dt,bounced=False,
                                     advance=lambda stamp,packet=packet:(packet[:3],packet[3:]))
        engine.observe(j,SimpleNamespace(latest=latest),q,ref)
    assert engine.sync()
    coach.in_rank,coach.metrics,coach.decision_tick = False,{},engine.tick
    return ref


def run():
    p = check()
    rows = []
    with archive.S.C.speed.fast_court():
        teacher.worker([0],"teacher")
        coach = teacher.TEACHER
        _,(_,_,stride,lo,hi) = archive.S.M.WORLD[0]
        for g in p["games"]:
            src = _read(Path(g["file"]))["record"]
            z = _read(archive.ROOT/f'game-{g["index"]:02}.json.gz')
            for item,c in zip(z["rows"],g["cases"],strict=True):
                start = process_time()
                t = c["t"]+DELAY
                b = item["results"]["after10"]
                ref = load_state(coach,src["public_demonstration"],t)
                motions = [nominal.goals(ref,np.array(u),stride,lo,hi) for u in
                           (src["actions"][t:t+21],b["commands"][DELAY:DELAY+21])]
                dt = process_time()
                loss,legal,_,_,_ = coach.trial(motions,long=True)
                assert np.isfinite(loss).all()
                rows.append(dict(game=g["index"],leg=c["leg"],paid=bool(b["legal"]),loss=loss.tolist(),
                         prediction=legal.tolist(),init=dt-start,score=process_time()-dt))
    paid = [v for v in rows if v["paid"]]
    missed = [v for v in rows if not v["paid"]]
    correct = [sum(r["prediction"][1] for r in paid),sum(not r["prediction"][1] for r in missed)]
    balanced = .5*(correct[0]/len(paid)+correct[1]/len(missed))
    ordered = sum(v["loss"][0]<v["loss"][1] for v in missed)
    demos = sum(v["prediction"][0] for v in rows)
    cpu = sum(r["init"]+r["score"] for r in rows)
    assert len(rows)==62 and len(missed)==15
    passed = ordered>=12 and balanced>=.85 and demos>=55 and cpu<.1*_read(archive.ROOT/"summary.json")["cpu"]
    print(correct,balanced,ordered,demos,cpu,passed,flush=True)
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),rows=rows,correct=correct,balanced=balanced,
                                   ordered=ordered,demos=demos,cpu=cpu,passed=passed))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","run"])
    design() if ap.parse_args().mode=="design" else run()
