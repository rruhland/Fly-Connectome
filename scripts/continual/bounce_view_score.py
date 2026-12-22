"""Vision 01. Reproject public tracks. Simulation events enter grading only."""
import json
from pathlib import Path

import numpy as np

from .bounce_body_score import load, PANELS
from .bounce_view import View

ROOT = Path("artifacts/real_bouncing/vision01")


def project(history, seed, camera, missed):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-u[1], u[0]])
    mag, tilt = [(550., .15), (900., .69)][camera]
    center = None
    index = 0
    for i, (x,*_) in enumerate(history):
        if x is None or x[6]:
            continue
        if center is None:
            center = np.array(x[:3])
        dx, dy, dz = np.array(x[:3])-center
        xy = [320.,240.] + mag*(dx*u + (dy*np.sin(tilt)+dz*np.cos(tilt))*v)
        xy += rng.normal(0., .65, 2)
        r = .020*mag+rng.normal(0., .35)
        index += 1
        if not missed or index%7:
            yield (i-3)/60, (*xy,r)


def evaluate(samples, contacts):
    view = View()
    forecasts, scored, prior = [], [], []
    for t, p in samples:
        estimate = view.predict(t)
        if estimate is not None and len(prior) >= 2:
            (before,a), (last,b) = prior[-2:]
            naive = b+(t-last)*(b-a)/(last-before)
            crossed = any(last < c <= t for c in contacts)
            scored.append((crossed, float(np.linalg.norm(p[:2]-estimate)),
                           float(np.linalg.norm(p[:2]-naive))))
        value = view.observe(t, p)
        if value is not None:
            forecasts.append((t, value[2]))
        prior.append((t,np.array(p[:2])))
    # Score against the next event in a fixed pre-impact window. Early and
    # missed predictions count against coverage, even on the initial release.
    windows = [[abs(t+dt-c) for t,dt in forecasts if c-.1 <= t < c] for c in contacts]
    return dict(samples=len(prior), scored=scored, contacts=len(contacts),
                found=view.contacts, covered=sum(bool(x) for x in windows),
                errors=[d for row in windows for d in row])


def summarize(rows):
    all_errors = [x for row in rows for x in row["errors"]]
    scored = [x for row in rows for x in row["scored"]]
    def avg(crossed):
        s = [x[1:] for x in scored if x[0] == crossed]
        return dict(n=len(s), learned=float(np.mean([x[0] for x in s])) if s else None,
                    velocity=float(np.mean([x[1] for x in s])) if s else None)
    contacts = sum(r["contacts"] for r in rows)
    covered = sum(r["covered"] for r in rows)
    return dict(samples=sum(r["samples"] for r in rows), forecasts=len(scored),
                between=avg(False), crossing=avg(True), contacts=contacts, covered=covered,
                detected=sum(r["found"] for r in rows), countdown_coverage=covered/contacts,
                countdown_samples=len(all_errors),
                countdown_mae_ms=1000*float(np.mean(all_errors)) if all_errors else None,
                within_33ms=sum(e<=.033 for e in all_errors)/len(all_errors) if all_errors else None)


def report():
    result = {}
    for panel in PANELS:
        for missed in (False,True):
            rows = []
            for i in range(4):
                d = load(Path("artifacts")/panel/f"reset-{i}.json.gz")["record"]
                contacts = [e["time"] for e in d["tape"]["events"] if e["kind"]=="contact"]
                for camera in (0,1):
                    samples = project(d["history"], 20300+2*i+camera, camera, missed)
                    rows.append(evaluate(samples, contacts))
            summary = summarize(rows)
            gap = summary["between"]
            result[panel+("_missed" if missed else "_full")] = dict(
                **summary, passed=gap["learned"] < gap["velocity"] and summary["countdown_coverage"]>=.5,
                views=[summarize([row]) for row in rows])
    return result


if __name__ == "__main__":
    result = report()
    (ROOT/"results.json").write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    for panel,row in result.items():
        print(panel, {k:v for k,v in row.items() if k!="views"})
