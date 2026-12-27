"""CL1746 exploratory monitor. Inputs are pitch encoders and delayed side centers."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import between_reads_score as score

ROOT = score.ROOT
LEVER = np.deg2rad([-.282784, -.309566, -.237982])*1000
FREQ = np.r_[8:21:2, 22:39:4]
PAIRS = np.array([(i, j) for i in range(7) for j in range(7, len(FREQ))])
GENERIC = ((14, .5), (30, .25))
ROLES = ("carry", "reset", "frozen", "single", "generic", "visible", "still", "rigid_path")


def modes(z, when):
    """Response to velocity increments at 30 Hz, then stop at the last reading."""
    delta = 30*np.diff(z, prepend=z[0], append=z[-1])
    impulses = np.diff(delta)
    age = np.maximum(0, np.ravel(when)[:, None]-np.arange(len(z))/30)
    return np.stack([-(np.sin(w*age)*np.exp(-.2*w*age))@impulses/w for w in FREQ])


def centered(x):
    return x-x.mean(axis=-1, keepdims=True)


def evidence(z, marks):
    """Each mode choice keeps its own best image age and scale for this stroke."""
    if len(marks) < 12 or np.ptp(z) < 5:
        return None
    stamp, pixel, radius = np.asarray(marks).T
    t = stamp[None, :]-np.arange(13)[:, None]*.005
    y = -centered(pixel)*76/np.median(radius)
    rigid = centered(np.interp(t, np.arange(len(z))/30, z))
    bends = centered(modes(z, t).reshape(len(FREQ), *t.shape))

    def solve(options):
        # Design is indexed by frequency choice, image age, regressor, mark.
        x = np.concatenate((np.broadcast_to(rigid, (len(options), 1, *t.shape)),
                            bends[options]), axis=1).swapaxes(1, 2)
        width = x.shape[2]
        ridge = np.array([100.] + [9.]*(width-1))
        prior = np.eye(width)[0]
        lhs = x@x.swapaxes(-1, -2) + np.diag(ridge)
        rhs = x@y + prior*ridge
        coef = np.linalg.solve(lhs, rhs[..., None])[..., 0]
        scale = np.clip(coef[..., :1], .75, 1.25)
        gains = np.clip(coef[..., 1:]/scale, 0., 1.)
        fit = np.concatenate((scale, gains*scale), axis=-1)
        loss = np.sum(((fit[..., None, :]@x)[..., 0, :]-y)**2, axis=-1)
        loss += ((fit-prior)**2)@ridge
        ages = loss.argmin(1)
        costs = loss.min(1)
        models = [tuple((int(FREQ[j]), float(g)) for j, g in
                        zip(o, gains[i, ages[i]], strict=True)) for i, o in enumerate(options)]
        return costs, models

    cost, models = solve(PAIRS)
    single, one = solve(np.arange(len(FREQ))[:, None])
    return cost, models, one[single.argmin()]


class Monitor:
    """Preserve frequency evidence across strokes. Do not retain measured positions."""
    def __init__(self):
        self.cost = np.zeros(len(PAIRS))
        self.first = None

    def predict(self, pitch, stop, marks):
        # pitch starts at the film's first read. Image stamps use the same
        # origin. The last encoder must precede the forecast interval.
        z = np.asarray(pitch)@LEVER
        if not 0 < stop < len(z) or any(t > stop/30+1e-9 for t, _, _ in marks):
            raise ValueError("Invalid prefix")
        usable = [m for m in marks if m[0] >= .06 and m[2] > 0]
        observation = evidence(z[:stop+1], usable)
        if observation is None:
            carry = reset = single = GENERIC
        else:
            cost, models, single = observation
            self.cost += cost
            carry = models[self.cost.argmin()]
            reset = models[cost.argmin()]
            if self.first is None:
                self.first = reset
        fitted = dict(carry=carry, reset=reset, frozen=self.first or GENERIC,
                      single=single, generic=GENERIC)
        bend = modes(z, (len(z)-1)/30 + np.arange(61)/600)

        def forecast(model):
            face = sum(g*bend[np.searchsorted(FREQ, w)] for w, g in model)
            return float(max(abs(face-face[0]).max(), 12*abs(np.diff(face)).max()))

        predictions = {k: forecast(v) for k, v in fitted.items()}
        visible = None
        if len(usable) >= 2:
            a, b = usable[-2:]
            if b[0] > a[0]:
                visible = float(7.6*abs(b[1]-a[1])/(b[0]-a[0])/np.median([m[2] for m in usable]))
        predictions.update(still=0., visible=visible)
        return dict(sufficient=observation is not None, marks=len(usable),
                    models=fitted, risk=predictions)


def trace_file(roster, player, group):
    directory = "cl1737_timing_transfer"
    if roster == "1736":
        directory = ("cl1726_adaptive_level" if player in ("prior", "adapt")
                     else "cl1736_coupled_timing")
    return ROOT.parent / directory / f"{player}-{group}.json.gz"


def risk(window):
    return max(window["excursion"], window["speed"]/50)


def collect(simulate, row, film, trace, observer):
    stop = row["stop"]
    if stop is None:
        return dict(status="inactive" if row["start"] is None else "open")
    target = row["motion"]["base"]["hold"]["first"]
    j = stop + int(round(30*target["at"]))
    # Rigid output changes the face alone and leaves all five joints intact.
    # Ignore the initial bending offset as only the expiry tail is graded.
    p = np.array(film["params"])
    p[[130, 135]] = 0
    u = np.pad(film["tape"], ((0, row["extra"]), (0, 0)), mode="edge")
    rigid = simulate(p, u, "base", trace=True)
    first = score.hold(rigid[20*stop:20*stop+301])["first"]
    assert first["at"] == target["at"]
    if j >= len(trace):
        return dict(status="extended", rigid=risk(first), actual=risk(target))
    # The evaluator fixes the read. Cross-check public pitch and repeated
    # counts, including both extra joints in the CL1746 simulated interface.
    enc = np.array([t["encoder"] for t in trace[:j+1]])
    counts = np.floor(rigid[:20*j+1:20, :5]/score.TICK+.5)
    np.testing.assert_array_equal(enc, counts[:, 1:4]*score.TICK)
    assert np.array_equal(counts[-2], counts[-1])
    marks = [(stamp-1/30, mark[1], mark[2]) for t in trace[:stop+1]
             for stamp, mark in t["obs"]["frames"] if mark is not None]
    trial = observer.predict(enc, stop, marks)
    trial["risk"]["rigid_path"] = risk(first)
    return dict(status="measured", actual=risk(target), **trial)


def errors(rows, role):
    pairs = [(r["actual"], r["risk"][role]) for r in rows if r["risk"][role] is not None]
    if not pairs:
        return None
    y, pred = np.array(pairs).T
    return dict(n=len(y), flagged=int(sum(y > 1)), mae=float(abs(y-pred).mean()),
                misses=int(sum((y > 1) & (pred <= 1))), false=int(sum((y <= 1) & (pred > 1))))


def summary(rows):
    complete = [r for r in rows if r["status"] == "measured"]
    splits = dict(all=complete, first=[r for r in complete if r["offer"] == 0],
                  later=[r for r in complete if r["offer"] > 0],
                  changed=[r for r in complete if r["offer"] in (2, 3)],
                  restored=[r for r in complete if r["offer"] >= 4])
    for g in range(4):
        splits[f"omit{g}"] = [r for r in splits["later"] if r["group"] != g]
    return {label: {k: errors(data, k) for k in ROLES} for label, data in splits.items()}


def main():
    from . import between_reads as br, repeat_cause
    archive = br.load_archive()
    inputs = ROOT/"results.json.gz"
    rows = json.loads(gzip.decompress(inputs.read_bytes()))["rows"]
    files = [inputs, ROOT/"HOLD.md", Path(__file__), Path(br.__file__), Path(score.__file__)]
    data, states, traces = [], {}, {}
    with br.runtime() as simulate:
        for r in rows:
            roster, group, player = r["roster"], r["group"], r["player"]
            path = trace_file(roster, player, group)
            if path not in traces:
                traces[path] = json.loads(gzip.decompress(path.read_bytes()))
                states[path] = Monitor()
                files.append(path)
            rec = traces[path][r["offer"]]
            film = archive[roster][6*group+r["offer"]][player]["film"]
            assert rec["seed"] == film["seed"] == r["seed"]
            result = collect(simulate, r, film, rec["trace"][16:], states[path])
            data.append({k: r[k] for k in ("roster", "group", "offer", "seed", "player")} | result)
    stats = {roster: {name: summary([r for r in data if r["roster"] == roster
                                     and r["player"] == name]) for name in score.actors(roster)}
             for roster in archive}
    output = dict(rows=data, summary=stats, cpu=br.cpu(), pins=repeat_cause.pins(files))
    with (ROOT/"hold.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(output, allow_nan=False).encode(), mtime=0))
    print(output["cpu"])


if __name__ == "__main__":
    main()
