"""CL1855. Evaluate motion and previous optical evidence on matched camera histories."""
from pathlib import Path

import numpy as np

from . import travel_rate_fit as fit, context_reuse as memory, pitch_slew_fit as quality, arc_crossing
from . import kernel_recall_film as films
from .kernel_recall_film import action, base, src, pair, STEP, SIZE

ROOT = fit.ROOT
ROLES = ("ordinary", "carry", "erase", "always", "reverse", "best")


def selection(bank, r, n):
    origin = np.array(r["prefix"]["origin"][1:4])/STEP
    args = (r["local_body"], origin)
    active, source = bank.choose(*args, "carry")
    reverse, _ = bank.choose(*args, "reverse")
    lesson = memory.observe(r["detections"])
    bank.add(*args, lesson)
    choice = [0, int(active), 2*int(active), 1, int(reverse), int(n[1]>n[0])]
    return choice, source, lesson


def play_one(play, sim, r, e, w, bank):
    x = e["landing"]
    state = e["state"]
    ctx = fit.motor.describe(e["frames"], e["origin"], state)
    a = np.concatenate(([x], *(fit.motor.rates(x, ctx, w[None], erase) for erase in (False, True))))
    u, q = play(e["p"][0], e, a, np.repeat(state[None], len(a), axis=0))
    action.record(e, u, q, sim, r)
    n, h = pair.common.grade(sim, e, u)
    raw = sim(e["p"][0], u, e["setup"])
    choice, source, lesson = selection(bank, r, n[6])
    if ctx is not None:
        _, turn, issued, tail = pair.common.base.motion.motion(e, q, u)
        lo, hi = e["r"]["start"]-1, min(e["stop"]+1, u.shape[1])
        real = np.array([t["measured"] for t in r["trace"][16:]])
        full = np.repeat(real[None], len(u), axis=0)
        full[:, :, 1:4] = q
        speed, jerk, rapid = quality.metrics(full[:, lo:hi])
        cspeed, cjerk, crapid = quality.metrics(u[:, lo:hi]*STEP)
        length = hi-lo-1
    else:
        turn, issued, tail, speed, jerk, rapid, cspeed, cjerk, crapid = np.zeros((9, len(u)))
        length = 0
    return dict(seed=r["seed"], choice=choice, source=source, lesson=lesson, counts=n, strict=h,
                length=length, turn=turn, issued=issued, tail=tail, speed=speed, jerk=jerk,
                rapid=rapid, cspeed=cspeed, cjerk=cjerk, crapid=crapid, hits=raw[:, :4],
                changed=np.any(u!=u[0], axis=(1, 2)), weak=bool(e["p"][0][109]<.7))


def aggregate(rows):
    weights = [r["length"] for r in rows]
    out = {}
    for j, role in enumerate(ROLES):
        ix = [r["choice"][j] for r in rows]
        def take(field):
            return np.array([r[field][k] for r, k in zip(rows, ix, strict=True)])
        n, h = [np.array([np.asarray(r[key])[:, k] for r, k in zip(rows, ix, strict=True)])
                for key in ("counts", "strict")]
        weak = np.array([r["weak"] for r in rows])
        score = n[:, 6]
        delta = score - np.array([r["counts"][6][0] for r in rows])
        total = {k:take(k).sum() for k in ("turn", "issued", "rapid", "crapid", "changed")}
        means = {k:np.average(take(k), weights=weights) for k in ("speed", "jerk", "cspeed", "cjerk")}
        out[role] = dict(**total, **means, n=score.sum(), high=h[:, 6].sum(), floor=n.min(1).sum(),
                         pairs=(n.min(1)>=2).sum(), weak=score[weak].sum(), reach=(score[:, None]>=np.arange(1, 5)).sum(0),
                         lost=np.sum((score==0)&(delta<0)), selected=np.count_nonzero(ix),
                         gain=delta.clip(min=0).sum(), loss=-delta.clip(max=0).sum())
    return out


def main():
    data = pair.read(fit.FIT)
    w = np.asarray(data["w"])
    assert src.pins(list(map(Path, data["pins"])))==data["pins"]
    files = [*films.inputs(), Path(films.__file__), Path(quality.__file__), Path(__file__),
             Path(memory.__file__), Path(arc_crossing.__file__),
             Path(fit.motor.__file__), Path(fit.__file__), fit.FIT, ROOT/"PROTOCOL.md"]
    panels = {}
    with pair.runtime() as (play, sim):
        for panel, (count, width) in SIZE.items():
            params, _ = films.records(panel, files)
            rows = []
            for i, d in enumerate(params):
                if i%width==0:
                    bank = memory.Memory([])
                r = action.read(panel, i, files)
                e = films.build(panel, i, r, d)
                rows.append(play_one(play, sim, r, e, w, bank))
            assert len(rows)==count*width
            panels[panel] = dict(rows=rows, total=aggregate(rows))
    all_rows = [r for panel in panels.values() for r in panel["rows"]]
    base.write(ROOT/"results.json.gz", dict(panels=panels, total=aggregate(all_rows),
               pins=src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
