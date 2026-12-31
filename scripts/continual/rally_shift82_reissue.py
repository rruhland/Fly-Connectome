"""CL2082. Independently traverse archived observations to verify the four students."""
from pathlib import Path
from time import process_time_ns

import numpy as np

from . import rally_shift82_transfer as test
from .rally_shift82_transfer import K, ROOT, history, trial, motor

REPORT = ROOT/"reissue.json"


def history_windows(game):
    """Ignore evaluator fields and cut metadata. Consume only public cues and reads."""
    routes = {a["cue"]:a.get("branch") for a in game["trials"] if "cue" in a}
    offset = 0
    for point, p in enumerate(game["points"]):
        obs = p["obs"]
        calls = [m for m in game["requests"] if offset <= m["tick"] < offset+len(obs)]
        for j, request in enumerate(calls):
            tick = request["tick"]
            if routes.get(tick) not in ("wide", "rejoin"):
                continue
            at = tick-offset
            end = min(tick+46, request.get("recovery", tick+46))-offset
            yield point, j, request["choice"]["f"], obs[at:end], p["actions"][at:at+K]
        offset += len(obs)


def replay():
    files = {Path(__file__), Path(test.__file__), trial.PRACTICE, test.BANK, test.TRANSFER}
    prior = trial.acquire(files)
    base = np.load(trial.PRACTICE)
    bank = np.load(test.BANK)
    inv = motor.Inverse(base["gram"], base["rhs"], int(base["n"]))
    data = test.verify(test.TRANSFER)
    times, windows, total = [], 0, 0
    for panel in ("reuse", "later"):
        models = test.students(bank, inv)
        rows = iter(r for r in data["rows"] if r["panel"] == panel)
        folder, label = trial.PANELS[panel]
        for i in range(24):
            source = ROOT.parent/folder/f"{label}-{i}.json.gz"
            files.add(source)
            for p, j, f, obs, prefix in history_windows(history.read(source)["game"]):
                packets = [o[1] for o in obs[:K+1]]
                state = trial.optical.glimpse(f, packets)
                estimate = np.asarray(f) if state is None else prior.predict(state)
                q = np.array(obs[K][2])
                previous = np.array(obs[K-1][2])
                reference = np.array(obs[K][3])
                results = {}
                for key, model in models.items():
                    a, b = (reference, reference) if key.startswith("reference") else (q, previous)
                    before = process_time_ns()
                    movement, code = model.action(estimate, a, b, reference, base["limits"])
                    times.append((process_time_ns()-before)/1.e6)
                    results[key] = np.vstack((np.asarray(prefix)[:, :5], movement))
                r = next(rows)
                assert r["sample"]["index"] == [i,p,j]
                np.testing.assert_array_equal(estimate, r["sample"]["predicted"])
                windows += 1
                for key, model in models.items():
                    assert r["before"][key] == model.inverse.n
                    native = r["values"][key]
                    n = min(46, len(native["q"]))
                    np.testing.assert_array_equal(results[key][:n], native["tape"][:n])
                    total += n
                    writes = model.observe([o[2] for o in obs], [o[3] for o in obs])
                    assert r["added"][key] == writes
        assert next(rows, None) is None
    trial.save(REPORT, files, windows=windows, movements=len(times), commands=total,
               milliseconds=np.percentile(times, [50,95,99,100]))
    print(windows, len(times), total, np.percentile(times,[50,95,99,100]))


if __name__ == "__main__":
    replay()
