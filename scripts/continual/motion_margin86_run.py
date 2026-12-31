"""CL2086. Screen and report in-memory numerical motion diagnostics."""
import argparse
import json
from time import process_time

import numpy as np

from . import motion_margin86 as m


def threshold(v, n):
    need = m.GRAVITY*n/240
    if v <= 0:
        return None
    return float((need-v)/(need+v))


def summarize(u, n, selectors, amp, results, pair):
    rows = {}
    for key, values in results.items():
        i = int(np.argmax(values))
        if values[i] <= 0:
            rows[key] = None
            continue
        rows[key] = dict(n=n, support=int((values>0.).sum()), id=i, speed=float(values[i]),
                         needed=threshold(values[i], n), design=selectors[i].tolist(),
                         amplitudes=amp[i].tolist(), command=m.cyclic_metrics(u[i:i+1, -m.span(n):])[0].tolist(),
                         measured=[r["motion"][i].tolist() for r in pair],
                         peak=[float(r["speed"][i]) for r in pair])
    return rows


def preferable(rows):
    valid = [r for r in rows if r]
    return min(valid,key=lambda v:v["needed"]) if valid else None


def save(name, row):
    path = m.ROOT / name
    text = json.dumps(row, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"Unexpected existing {name}")
    else:
        with path.open("x") as f:
            f.write(text)


def screen(corrected=True):
    start = process_time()
    profiles = m.archive()
    cut = np.asarray(profiles["summary"]["all"]["measured"][1][2:])
    best = {}
    logs = {}
    total = 0
    for limit in m.LIMITS:
        for centered in (False, True):
            label = limit + ("_center" if centered else "_offset")
            curves = {}
            grouped = []
            for n in m.PERIODS:
                u, indices, amp = m.bank(n,limit,centered)
                u = m.complete(u,n,corrected)
                pair = [m.analyze(m.replay(u,arm,m.horizon(n,corrected)),n,cut) for arm in m.BODIES]
                scores = m.screens(pair)
                if corrected:
                    exposure = profiles["summary"]["all"]
                    cmd = m.cyclic_metrics(u[:, -m.span(n):])
                    within = (cmd[:,[0,2]] <= np.asarray(exposure["command"][1])[[0,2]]).all(1)
                    for body in pair:
                        within &= body["motion"][:,0] <= exposure["measured"][1][0]
                    scores["duty"] = np.where(within, scores["smooth"], -1.)
                rows = summarize(u,n,indices,amp,scores,pair)
                total += len(u)
                grouped.append(rows)
                curves[n] = {k: (v["needed"] if v else None) for k,v in rows.items()}
            logs[label] = curves
            best[label] = {k:preferable([row[k] for row in grouped]) for k in grouped[0]}
            print(label, {k:round(r["needed"],4) if r else None for k,r in best[label].items()},
                  round(process_time()-start,3),flush=True)
    save("full_screen.json" if corrected else "screen.json", dict(profiles=profiles, total=total, curves=logs, best=best))


if __name__ == "__main__":
    start = process_time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--short", action="store_true")
    screen(not parser.parse_args().short)
    print("Screen CPU seconds", round(process_time()-start,3))
