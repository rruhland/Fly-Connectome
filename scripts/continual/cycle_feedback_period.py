"""CL1801. Test one period criterion from CL1798 on historical first and repeat offers."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import cycle_feedback as motor

ROOT = Path("artifacts/cl1801_cycle_feedback")

SOURCE = ROOT/"results.json.gz"


def opportunity(frames, phase):
    latest = None
    for t, features in zip(frames, phase, strict=True):
        event = t["effect"]
        if event["n"] >= 1 and event["request"]:
            latest = -event["request"]["incoming"]*60/9.81
        if features[0]:
            if latest is None:
                raise ValueError("Clock without a public estimate")
            return latest
    return None


def gate(row, period):
    out = dict(row, opportunity=period)
    enabled = period is not None and period >= 8.
    if not enabled:
        choices = [0, 0, 0, 0, 4, 4]
        out["slots"] = []
        for i, j in enumerate(choices):
            s = dict(row["slots"][j], role=row["slots"][i]["role"])
            if i != j:
                s.update(first=None, changes=0)
            out["slots"].append(s)
    out["enabled"] = enabled
    return out


def original(files, controls):
    from . import cycle_feedback_score as score
    out = {}
    for name, panel in controls["panels"].items():
        rows = []
        data = (r for f, r, _ in score.examples(int(name), files) if f is not None)
        for row, history in zip(panel["rows"], data, strict=True):
            assert row["seed"] == history["seed"]
            start, stop = row["onset"], row["stop"]
            frames = [] if start is None else history["trace"][16+start:16+stop]
            rows.append(gate(row, opportunity(frames, row["phase"])))
        out[name] = summarize(rows)
    return out


def archives(files):
    from . import strike_lookup
    from .cycle_feedback_data import common, engine, pins
    data, prior = [json.loads(gzip.decompress(f.read_bytes())) for f in (common.PRED, common.MOVES)]
    for source in (data, prior):
        assert pins(map(Path, source["pins"])) == source["pins"]
    paths = []
    for (key, f, row), read, old in zip(strike_lookup.streams(paths), data["rows"], prior["rows"], strict=True):
        assert key == read["panel"] == old["panel"]
        assert f["seed"] == read["seed"] == old["seed"]
        e = engine.train.films.film.example(f, row, "recent", engine.BASE)
        p = np.asarray(f["params"])
        state = engine.run.start(1)[0]
        state[:24] = read["initial"][0]
        phase, cross = motor.phase(e["frames"])
        first, _ = motor.phase(e["frames"], False)
        e.update(phase=phase, fixed=first, cross=cross, x0=engine.fit.baseline(e), state=state,
                 p=[p], setup=engine.fit.law.calibration("constant", p[109], 2., 0.))
        # Here the reference is the CL1756 reset reissue, not the older optical owner.
        # CL1608 overwrites all pitch from activation. The fixed prefix must agree.
        np.testing.assert_array_equal(e["tape"][:e["r"]["start"], 1:4], old["active"]["pitch"][0][:e["r"]["start"]])
        e["tape"] = e["tape"].copy()
        e["tape"][:, 1:4] = old["active"]["pitch"][0]
        yield key, row, e, old
    files.update(paths)


def summarize(rows):
    from . import cycle_feedback_score as score
    groups = {"all": rows, "weak":[r for r in rows if r["level"] < .7],
              "lively":[r for r in rows if r["level"] >= .7]}
    if "offer" in rows[0]:
        groups["first"] = [r for r in rows if r["offer"] == 0]
        groups["later"] = [r for r in rows if r["offer"] > 0]
    return {k: score.summarize(v) for k, v in groups.items()}


def main():
    from . import cycle_feedback_score as score
    from .cycle_feedback_data import common, engine, inputs, pins, write
    files = inputs() | set(common.inputs()) | {SOURCE, score.FIT, ROOT/"PERIOD.md", Path(__file__),
                                               Path(score.__file__), Path(score.motion_quality.__file__)}
    controls = json.loads(gzip.decompress(SOURCE.read_bytes()))
    assert pins(map(Path, controls["pins"])) == controls["pins"]
    weights = json.loads(score.FIT.read_bytes())["fits"]
    earlier = original(files, controls)
    rows, gated = [], []
    with engine.runtime() as (play, sim):
        for key, archive, e, old in archives(files):
            r = score.evaluate(e, archive, weights, np.array(old["active"]["phases"])[:, 0], play, sim)
            for i, name in ((0,"active"), (4,"fixed")):
                slot = r["slots"][i]
                np.testing.assert_array_equal(slot["pitch"], old[name]["pitch"][0])
                for k in ("phases","high_phases"):
                    np.testing.assert_array_equal(slot[k], np.array(old[name][k])[:, 0])
            r.update(panel=key, offer=e["r"]["offer"], group=e["r"]["group"])
            period = opportunity(e["frames"], r["phase"])
            r.update(opportunity=period)
            rows.append(r)
            gated.append(gate(r, period))
    assert len(rows) == 160
    results = dict(earlier=earlier, before=summarize(rows), gated=summarize(gated), rows=rows)
    for name, stats in (("examined", earlier["1770"]), ("quick", earlier["1787"]),
                        ("archive", results["before"]), ("gated", results["gated"])):
        for k, v in stats["all"].items():
            print(name, k, v["enabled"], v["hits"], v["heights"], v["floor"], v["depth"],
                  v["measured"]["pitch"], v["issued"]["pitch"])
    write("period.json.gz", results, files)


if __name__ == "__main__":
    main()
