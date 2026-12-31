"""CL2011. Replay identical targets under different settling responses."""
from pathlib import Path
from time import process_time

import numpy as np

from . import field_court as c, field_rates_score as audit, field_rates
from . import small_retain_panel as last

ROOT = Path("artifacts/cl2011_small_wave")
SIGNS = (-1, 0, 1)
save, load = last.earlier.save, last.earlier.load


def earlier():
    roster = load(last.ROOT/"roster.json.gz")["steady"]
    trials = load(last.ROOT/"steady.json.gz")["games"]["prior"]
    locations = [(i,j) for i,g in enumerate(roster["groups"]) if g in ("weak","slow_weak")
                 for j in range(1,6)]
    p = np.stack([roster["params"][i][j] for i,j in locations])
    rows = [trials[i][j] for i,j in locations]
    commands = np.asarray([r["command"] for r in rows])
    steps = np.arange(commands.shape[1])
    on = np.stack([(steps>=r["start"])&(steps<r["end"]) for r in rows])
    return p, commands, on, rows, locations


def replay(p, u, on):
    world = c.Court(p)
    trace = world.advance(u, dense=True)
    extra = world.advance(np.repeat(u[:,-1:], 15, axis=1))
    return audit.measured(trace, u, on, extra)


def first_request(u, on, limits):
    """Diagnostic on the archived tape only. Reproject the remaining rates."""
    v = np.diff(u[:,:,1:4], axis=1, prepend=0.)
    q = np.zeros((len(v), 3))
    rate = np.zeros_like(q)
    out = np.zeros_like(u)
    first = on.argmax(axis=1)
    for k in range(v.shape[1]):
        wanted = np.where((first==k)[:,None], np.minimum(v[:,k], limits), v[:,k])
        rate = np.where(on[:,k,None], field_rates.bound(wanted, q, rate), 0.)
        q += rate
        out[:,k,1:4] = q
    return out


def triggers(u, on):
    """Read of first possible wave from the issued shoulder increments."""
    v = np.diff(u[:,:,1], axis=1, prepend=0.)
    starts = []
    for rates, active in zip(v, on, strict=True):
        travel, hit = 0., None
        for k, delta in enumerate(rates):
            if delta*travel<=0.:
                if abs(travel)>=4.:
                    hit = [(k+.21)/30., float(travel)]
                    break
                travel = 0.
            travel += delta
        starts.append(hit)
    return starts


def score(rows):
    detail = audit.summary(rows)
    for k in range(4):
        hits = np.array([r["hits"][k] for r in rows if len(r["hits"])>k and
                         r["hits"][k][3]<=r["end"]/30.+1.e-10])
        detail[str(k+1)] = dict(n=len(hits), median=np.median(hits,axis=0) if len(hits) else None)
    return detail


def run():
    t0 = process_time()
    p, u, on, base, ix = earlier()
    standard = replay(p, u, on)
    for a,b in zip(base, standard, strict=True):
        for key in ("hits", "power", "strict", "measured", "issued"):
            assert a[key]==b[key]
    cases = {"original":(4,4,4), "shoulder":(2,4,4), "elbow":(4,0,4),
             "wrist":(4,4,0), "pair":(2,0,4), "soft":(2,0,0), "up":(0,-4,-4)}
    series = {}
    for k, limits in cases.items():
        targets = first_request(u,on,limits)
        if k=="original":
            np.testing.assert_array_equal(targets, u)
        first = triggers(targets, on)
        panels = []
        for sign in SIGNS:
            changed = p.copy()
            changed[:,106] = sign
            rows = replay(changed, targets, on)
            result = score(rows)
            panels.append(dict(sign=sign, rows=rows, summary=result))
            print(k,sign,result["powers"],result["runs"],result["strict"],
                  [np.round(result[str(j)]["median"][[0,1,3]]*1000,1).tolist()
                   for j in (1,2,3)],flush=True)
        series[k] = dict(command=targets, limits=limits, triggers=first, panels=panels)
    save(ROOT/"diagnosis.json.gz", dict(series=series, indices=ix, cpu=process_time()-t0))


if __name__=="__main__":
    run()
