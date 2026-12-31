"""CL2110. Matched native cut replays and fixed-movement perturbations."""
from dataclasses import asdict
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import high_crown110_fit as fit
from .high_crown110_fit import match, old, sample, motor, ROOT, TRAIN, checked, save

LOCK = ROOT/"LOCK.md"
FILES = {"practice":ROOT/"matched.json.gz", "transfer":ROOT/"transfer.json.gz"}
ROLES = ("held", "learned", "reverse")


def forecast(row, models, reader):
    """The grader alone can measure the original held plane error."""
    body, shift, weights = models
    refs = motor.arc.TRACK.references(np.array(row["ref"]), np.array(row["tape"]), np.array(row["limits"]))
    measured = motor.arc.TRACK.prediction(refs, weights)
    f = np.array(row["f"])
    early = motor.arc.encounter(body, shift, measured, f, 0)
    a = row["base"]["grades"][0]["approach"]
    offset = np.subtract(a[1:4], a[4:7])
    n = np.array(a[7:10])
    actual = (offset-(offset@n)*n)[2]
    lead = None
    if reader.signal is not None:
        k = reader.at
        late = motor.arc.prior.second(k, row["packet"][k])
        lead = motor.arc.encounter(body, shift, measured, late, k)[0]-k
    return dict(actual=actual,early=early[1][2] if early is not None else None,lead=lead)


def probe(court, row, state, models, rates):
    learned, reader = fit.replay(row, models, rates)
    held = np.array(row["tape"])
    signal = reader.signal
    actions = {"held":match.env.fixed(held)}
    if not np.array_equal(learned,held):
        assert reader.at < row["n"]
        actions.update(learned=match.env.fixed(learned),reverse=match.env.fixed(motor.pulse(held,signal,-rates)))
    results = court.run(state,actions,heights=(0.,))
    raw = results["held"]
    if "base" in row:
        assert row["base"] == raw
    if row["index"][0] in ("field","recent","new"):
        assert raw["grades"][0]["win"] == row["landed"]
    row["base"] = raw
    tapes = np.array([r["tape"] for r in results.values()])
    grades = np.stack([old.perturb(court,state,tapes,name) for name in old.SHIFTS], axis=1)
    for r,grade in zip(results.values(),grades,strict=True):
        assert grade[0].tolist() == [r["grades"][0][x] for x in ("hit","win")]
        r["checks"] = grade.tolist()
    return dict(index=row["index"], flight=row["flight"], n=row["n"], at=reader.at,
                signal=asdict(signal) if signal is not None else None,
                prediction=forecast(row,models,reader),results=results)


def run(stage):
    files = {Path(__file__), Path(fit.__file__)}
    if stage == "transfer":
        files.add(LOCK)
        expected = {s[66:]:s[:64] for s in LOCK.read_text().splitlines() if s[64:66]=="  "}
        assert expected == fit.pins(expected) and len(expected)>=6
    checked(motor.MODEL,files)
    rates = motor.load(files)
    fitted = sample.high.load(files)
    data = checked(TRAIN,files)
    existing = {r["flight"] for r in data["rows"]}
    cases = []
    with match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        if stage=="practice":
            stream = ((r,fit.state(r)) for r in data["rows"])
        elif stage=="transfer":
            bank = old.high.load(files)
            stream = ((r,s) for r,s,_ in sample.cases(court,files,sample.SEALED,bank,fitted))
        else:
            raise ValueError(stage)
        for row,state in stream:
            result = probe(court,row,state,fitted,rates)
            result["new"] = row["flight"] not in existing
            cases.append(result)
            print(row["index"]," ".join("".join("+" if w else "-" for _,w in r["checks"])
                        for r in result["results"].values()), round(process_time(),2),flush=True)
    save(FILES[stage],files,rows=cases,shifts=list(old.SHIFTS))


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run(sys.argv[1])
