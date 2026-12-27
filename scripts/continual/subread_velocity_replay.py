"""CL1887. Offline interval motion, synthetic observations and probe evaluator."""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

from . import subread_velocity as learner

ROOT = Path("artifacts/cl1887_subread_velocity")
PLAN = ROOT / "PROTOCOL.md"
LOCK = "30b7caeb8e91f45dd03a8a4e41562fd7165a1e5244ea34c452817b4225915e92"
EARLY = Path("artifacts/cl1741_timing_margin/results.json.gz")
SHORT = Path("artifacts/cl1884_short_flight/results.json.gz")
DATA = ROOT / "results.json.gz"
T = 1000/30
STEP = 360/4096
PATHS = ("base", "ahead", "behind", "cubic")
HORIZONS = (3, 5)
WINDOWS = (3, 5, 8, 12, 16, 20, 25, 30)
AGES = (4, 8, 16)
SHIFT = np.array([.25, -.25, .375])


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Trace:
    """Reconstruct CL1746 pitch angles at arbitrary times in counts from Ready."""

    def __init__(self, p, tape):
        base = p[111:114]
        requests = tape[:, 1:4] - base
        weights = np.diff(p[31:58].reshape(3, 9), axis=1, prepend=0.)
        now = np.column_stack([np.convolve(a, w)[:len(tape)]
                               for a, w in zip(requests.T, weights, strict=True)])
        self.mid = np.vstack((np.zeros(3), now[:-1])) + base*p[39:58:9]
        self.end = .04*(now - np.vstack((np.zeros(3), now[:-1]))) + self.mid
        self.start = np.vstack((self.mid[0], self.end[:-1]))
        self.wave = p[58:106].reshape(12, 4)
        self.onset, self.sign = np.zeros((2, len(tape)))
        travel, onset, sign = 0., -100., 0.
        for j, d in enumerate(np.diff(requests[:, 0], prepend=0.)):
            if d*travel <= 0.:
                if abs(travel) >= 4 and (j+.21-onset)*T >= self.wave[-1, 0]:
                    onset, sign = j+.21, np.sign(travel)*p[106]
                travel = 0.
            travel += d
            self.onset[j], self.sign[j] = onset, sign

    def at(self, times, path):
        """Times in control intervals. Use the left limit at exact read boundaries."""
        t = np.asarray(times, float)
        if (t.ndim != 1 or not np.isfinite(t).all() or np.any(t < 0)
                or np.any(t > len(self.end)) or path not in PATHS):
            raise ValueError("Invalid dense trajectory query")
        j = np.maximum(np.ceil(t).astype(int)-1, 0)
        f = (t-j)[:, None]
        a, b, c = self.start[j], self.mid[j], self.end[j]
        x = np.minimum(f/.96, 1.)
        q = a+(b-a)*x+(c-b)*np.maximum(0., (f-.96)/.04)
        if path in ("ahead", "behind"):
            sign = 1 if path == "ahead" else -1
            q += sign*(b-a)*x*x*(1-x)**2
        elif path == "cubic":
            s = np.clip((f-.21)/.75, 0., 1.)
            q += .75*((c-b)/.04-(b-a)/.96)*s*s*(s-1)
        ages = (t-self.onset[j])*T
        disturbance = np.column_stack([np.interp(ages, self.wave[:, 0], w, left=0., right=0.)
                                       for w in self.wave[:, 1:].T])
        return q + disturbance * self.sign[j, None]/STEP


def quantize(position, offset=0.):
    return np.floor(position+offset+.5)


def observations(trace, path, start, k):
    t = start + np.arange(k+1)
    previous = t[1:]
    def value(ms, offset=0.):
        return quantize(trace.at(previous-ms/T, path), offset)
    q = quantize(trace.at(t, path))
    d = np.diff(q, axis=0)
    def rate(window, age=0., offset=0.):
        return (value(age, offset)-value(age+window, offset))*(T/window)
    rates = {str(w): rate(w) for w in WINDOWS}
    rates.update({f"age{age}": rate(16, age) for age in AGES})
    # The final 4% of every modeled interval has the same slope on all paths.
    instant = (trace.at(previous, path)-trace.at(previous-1.e-4, path))/1.e-4
    normal = rates["16"]
    rates.update(position=d, full=rate(T), instantaneous=instant,
                 stale=rate(16, T), repeat=normal[np.arange(k)//2*2],
                 inverted=-normal, low=.8*normal, high=1.2*normal,
                 reverse=normal[::-1], shifted=rate(16, offset=SHIFT))
    np.testing.assert_array_equal(rates["full"], d)
    readings = {}
    for case, v in rates.items():
        pos = quantize(trace.at(t, path), SHIFT) if case == "shifted" else q
        readings[case] = learner.observe(pos, v)[-1]
    return readings


def eligible(tape, start, stop, origin, limits):
    """CL1884 pitch acceleration, speed, braking room, travel and age limits."""
    p = tape[start:stop, 1:4]
    rate = np.diff(tape[start-1:stop, 1:4], axis=0)
    acc = np.diff(tape[start-2:stop, 1:4], n=2, axis=0)
    caps = np.where(limits[:, 1:] > .120-1/30, 4., 8.)
    lo, hi = np.minimum(0, origin)-p+34, p-np.maximum(0, origin)+34
    def room(x):
        return np.minimum(x, np.floor((x+4)/2))
    # Room is computed against the previous position as in CL1885 projection.
    return bool(np.all(np.abs(p) <= 34) and np.all(np.abs(p-origin) <= 34)
                and np.all(np.abs(rate) <= caps) and np.all(np.abs(acc) <= limits[:, :1])
                and np.all(rate <= room(lo+rate)) and np.all(-rate <= room(hi-rate))
                and (stop == len(tape) or np.max(np.abs(rate[-1])) <= 4))


def menu(example, k):
    start, stop = example["r"]["start"], example["stop"]
    tape = np.asarray(example["tape"], float)
    at = start+k
    # Do not alter the last target retained on expiry.
    out = {"keep": tape}
    if at+1 >= stop:
        return out
    cfg = start, stop, example["origin"], example["x"][:, :2]
    assert eligible(tape, *cfg)
    for axis in (1, 2, 3):
        for sign in (-1, 1):
            changed = tape.copy()
            changed[at, axis] += sign
            if eligible(changed, *cfg):
                out[f"{axis}:{sign}"] = changed
    return out


def contacts(sim, p, tape, path, deadline):
    h = sim(p, tape, path)
    hits = h[h[:, 3] > 0]
    active = hits[1:]
    powers = np.cumprod((active[:, 0] > .05) & (active[:, 1] >= .045)
                        & (active[:, 3] < deadline)).sum()
    return dict(hits=hits, powers=int(powers))


def evaluate(sim, p, tape, expected, start, stop, example=None):
    deadline = (stop+p[107])/30
    trace = Trace(p, tape)
    out, positions = {}, None
    for path in PATHS:
        dense = sim(p, tape, path, trace=True)
        # Independent Python detector against C++ motion on every 600 Hz sample.
        rec = trace.at(np.arange(len(dense))/20., path)
        np.testing.assert_allclose(rec*STEP, dense[:, 1:4], atol=1.e-9, rtol=0.)
        if positions is None:
            positions = dense[::20, :5]
        np.testing.assert_array_equal(positions, dense[::20, :5])
        raw = contacts(sim, p, tape, path, deadline)
        if path == "base":
            np.testing.assert_allclose(raw["hits"], np.array(expected).reshape(-1, 5),
                                       atol=1.e-7, rtol=0.)
        out[path] = dict(raw, samples={})
        for k in HORIZONS:
            if start is None or start+k >= stop:
                continue
            when = (start+k+p[107])/30
            info = dict(observed=observations(trace, path, start, k), when=when)
            if example is not None:
                choices = menu(example, k)
                info["probes"] = {"keep": raw}
                for name, v in choices.items():
                    if name == "keep":
                        continue
                    result = contacts(sim, p, v, path, deadline)
                    for original, changed in zip(raw["hits"], result["hits"]):
                        if min(original[3], changed[3]) <= when:
                            np.testing.assert_allclose(original[[0, 2, 3, 4]], changed[[0, 2, 3, 4]],
                                                       atol=1.e-8, rtol=0.)
                    info["probes"][name] = result
            out[path]["samples"][str(k)] = info
    for k in out["base"]["samples"]:
        values = [v["samples"][k]["observed"] for v in out.values()]
        assert all(a["position"] == a["full"] == 0 for a in values)
        assert np.ptp([v["instantaneous"] for v in values]) < 1.e-8
    return dict(start=start, stop=stop, deadline=deadline, paths=out)


def run():
    assert digest(PLAN) == LOCK
    from . import between_reads as replay, sliding_impact, short_flight as study
    pair = study.pair
    inputs = [PLAN, EARLY, SHORT, Path(__file__), Path(learner.__file__), Path(replay.__file__),
              sliding_impact.CONTACT, sliding_impact.sim.CPP, Path(sliding_impact.__file__),
              Path(study.__file__), Path(pair.__file__), Path(pair.common.__file__)]
    rows = []
    with replay.runtime() as sim:
        for roster, cases in replay.load_archive().items():
            for case in cases:
                film = case["both"]["film"]
                item = evaluate(sim, np.array(film["params"]), np.array(film["tape"], float),
                                film["expected"], film["start"], film["stop"])
                rows.append(dict(item, roster=roster, seed=case["seed"]))
        for case in read(SHORT)["rows"]:
            i = case["i"]
            p = np.asarray(case["params"])
            source = study.path(i, "online")
            inputs.append(source)
            r, = pair.read(source)
            assert r["seed"] == case["seed"]
            with study.config(i, "online"):
                example = pair.example(i, r, p, "active")
            f = example["r"]
            assert f["stop"] == example["stop"]
            if f["start"] is not None:
                for k in HORIZONS:
                    choices = menu(example, k)
                    pair.common.validate(example, np.stack(list(choices.values())))
            item = evaluate(sim, p, example["tape"], f["expected"], f["start"], f["stop"], example)
            assert item["paths"]["base"]["powers"] == case["online"]["n"]
            rows.append(dict(item, roster="1884", seed=case["seed"]))
    assert len(rows) == 72
    return dict(rows=rows, pins={str(p): digest(p) for p in inputs})


def main():
    from . import between_reads as replay
    data = run()
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":"),
                         default=lambda x: x.tolist()).encode()
    if DATA.exists():
        assert gzip.decompress(DATA.read_bytes()) == encoded
        print("Verified all replay records")
    else:
        with DATA.open("xb") as f:
            f.write(gzip.compress(encoded, mtime=0))
    print("CPU seconds", replay.cpu())


if __name__ == "__main__":
    main()
