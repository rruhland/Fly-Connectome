"""CL1904. Camera prediction error across attempts, no contact feedback."""
import gzip
import json

import numpy as np

from . import shaft_clock_score as score, arc_credit

ROOT = score.ROOT
LABELS = ("original", "current", "carry", "fixed", "latest", "frozen", "reverse")


def predict(forecast, memory):
    base, current = forecast["40"], forecast["current"]
    mean = float(np.mean(memory)) if memory else 0.
    return dict(original=base, current=current, carry=current+mean, fixed=base+mean,
                latest=current+(memory[-1] if memory else 0.), frozen=current+(memory[0] if memory else 0.),
                reverse=current-mean)


def observe(views, forecast):
    lows = arc_credit.lows(arc_credit.sight(views))
    if len(lows) >= 2:
        return float(np.clip(lows[1]*.001-(forecast["40"]+.040), -.10, .10))


def compare(rows, key):
    e = np.array([abs(r["error"][key]) for r in rows])
    a = np.array([abs(r["error"]["original"]) for r in rows])
    omit = [(a-e)[[r["history"] != g for r in rows]].mean() for g in {r["history"] for r in rows}]
    return dict(n=len(e), mae=e.mean(), improved=(a>e+.001).sum(), worse=(a<e-.001).sum(),
                omit=min(omit) if len(omit)>1 else None)


def run(records, fresh):
    memory, out = {}, []
    for r in records:
        history, reaction = r["history"], r["reaction"]
        prior = memory.setdefault((history,reaction), [])
        forecast = r["forecast"]
        if forecast is None:
            continue
        requested = predict(forecast["predicted"],prior)
        panel = "fresh" if fresh else history[:-1]
        i = r["seed"] - dict(fresh=190401,short=188401,lively=188201)[panel]
        path = score.pair(panel,i)[int(reaction)]
        film = score.load(path, [])[0]
        observation = observe(film["detections"], forecast["predicted"])
        row = dict(seed=r["seed"], history=history, slot=r["slot"], seen=len(prior),
                   reaction=reaction, residual=observation)
        if observation is not None:
            prior.append(observation)
        if r["second"] is not None and r["second"] > forecast["at"]:
            row["error"] = {k:1000*(v-r["second"]) for k,v in requested.items()}
        out.append(row)
    stats = {}
    for stage in ("all","later","first"):
        rows = [r for r in out if "error" in r and (stage=="all" or (r["slot"]>0)==(stage=="later"))]
        stats[stage] = {k:compare(rows,k) for k in LABELS}
    return dict(records=out, stats=stats)


def main():
    data = json.loads(gzip.decompress(score.RESULT.read_bytes()))
    report = {k:run(data[k],k=="fresh") for k in ("archive","fresh")}
    score.save(ROOT/"lesson.json",report)


if __name__ == "__main__":
    main()
