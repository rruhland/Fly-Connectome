"""CL2117. Native prefix trials and independent public reissue for each direct read."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from . import low_return117 as live
from . import rally_shift82_trial as store, rival_random_witness as archive
from . import rival_floor_shadow as geometry, rival_symmetry_match as match

ROOT = Path("artifacts/cl2117_low_return")
LOCK = ROOT/"lock.json"
DEV = {
    "cl2017_rival_guarded": ("earlier", "next"),
    "cl2028_rival_fresh": ("carry", "frozen"),
    "cl2071_rival_renew": ("carry", "fixed"),
    "cl2077_rival_field": ("carry", "frozen", "reference"),
    "cl2095_rally_continuation": ("carry", "frozen"),
    "cl2100_rally_random": ("carry", "frozen", "reference"),
}
TEST = {"cl2109_rally_boundary": ("carry", "frozen")}


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inputs():
    files = {ROOT/"PROTOCOL.md", ROOT/"SUPPORT.md", Path(__file__),
             *(Path(m.__file__) for m in (live, store, store.history, match, archive, geometry))}
    skill = live.wide.load(files)
    return skill, files


def offers(folder, label, count, files):
    folder = ROOT.parent/folder
    path = folder/f"cuts-{label}.npz"
    files.add(path)
    with np.load(path, allow_pickle=False) as data:
        cuts = {tuple(row[0]): dict(zip(data.files, row, strict=True))
                for row in zip(*(data[k] for k in data.files), strict=True)}
    assert {k[0] for k in cuts} == set(range(count))
    for i in range(count):
        source = folder/f"{label}-{i}.json.gz"
        files.add(source)
        item = store.history.read(source)
        assert item["i"] == i
        for p, j, n, req, offset, trial, ticks in archive.windows(item["game"]):
            t = req["tick"] - offset
            state = [cuts.pop((i, j, n, tick-offset)) for tick in ticks][-1]
            if not n or trial.get("branch") != "low":
                continue
            index = [folder.name[:6] + "-" + label, i, j, n]
            observations = p["obs"][t:t+46]
            end = min(len(observations), req.get("recovery", req["tick"]+46)-req["tick"])
            assert end > live.K and t > 0
            seen = observations[:live.K+1]
            cue = req["choice"]["f"]
            actions = p["actions"][t:t+46]
            prev, last = p["obs"][t-1][2], p["actions"][t-1]
            marker = digest([cue, seen, prev, last, actions[:live.K]])
            tape = np.zeros((46, 5))
            tape[:len(actions)] = np.array(actions)[:, :5]
            grade = p["placements"]["delivered"][n]
            args = (cue, prev, last, [o[1] for o in seen])
            yield dict(index=index, prefix=marker, end=end, landing=bool(grade["near_landed"]),
                       hit=bool(grade["near_contact"])), state, tape, observations, args
    assert not cuts


class Issue:
    """After a takeover only new native encoders and integrated references are needed."""

    def __init__(self, reader, skill, limits, args, tape):
        cue, prev, last, self.frames = args
        self.actor = reader(skill, limits, cue, prev, last)
        self.tape = tape

    def __call__(self, k, q, ref):
        if k >= 46:
            return np.zeros(5)
        # After the initial prefix the prior commands matter only on a bypass.
        x = self.frames[k] if k <= live.K else None
        return self.actor.step(x, q, ref, self.tape[k])


def reissue(build, result, limits, original):
    checks = 0
    fresh = build()
    r = np.array(original)
    for k, q in enumerate(result["q"][:46]):
        u = fresh(k, np.array(q), r)
        np.testing.assert_allclose(u, result["tape"][k], atol=1.e-9, rtol=0.)
        r = np.clip(r + limits[0]*u, *limits[1:])
        checks += 1
    return checks


def trial(court, skill, case, develop):
    meta, state, tape, obs, args = case
    readers = {"low": live.Low}
    if develop:
        readers["wide"] = live.wide.Wide
    def build(role):
        return Issue(readers[role], skill, court.limits, args, tape)
    actors = {r: build(r) for r in readers}
    results = court.run(state, {"archive": match.env.fixed(tape), **actors})
    a = results["archive"]
    g = a["grades"][0]
    assert (g["win"], g["hit"]) == (meta["landing"], meta["hit"]), meta["index"]
    n = min(len(obs), len(a["q"]))
    np.testing.assert_allclose(a["q"][:n], [o[2][:5] for o in obs[:n]], atol=1.e-7, rtol=0.)
    issued = {}
    for role, actor in actors.items():
        v = results[role]
        np.testing.assert_array_equal(v["tape"][:live.K], tape[:live.K])
        np.testing.assert_array_equal(v["q"][:live.K+1], a["q"][:live.K+1])
        assert actor.actor.use is not None
        if not actor.actor.use:
            assert v == a
        for old in (a, v):
            g = old["grades"][0]
            if g["hit"]:
                assert g["approach"][0]*60. > live.K
        count = reissue(lambda: build(role), v, court.limits, obs[0][3][:5])
        issued[role] = dict(use=bool(actor.actor.use), checked=count)
    reader = actors["low"].actor
    if develop and reader.reader.use == reader.use:
        assert results["low"] == results["wide"]
    geometry.measure(court, state, results, 46)
    return dict(**meta, issued=issued, cost=reader.reader.cost, height=reader.height,
                results=results, checked=n)


def lock():
    dev = ROOT/"development.json.gz"
    _, files = inputs()
    files.update([dev, ROOT/"development.json", Path(__file__).with_name("low_return117_score.py")])
    provenance = store.history.read(dev)["pins"]
    assert provenance == store.history.pins(provenance)
    files.update(map(Path, provenance))
    with LOCK.open("x") as output:
        json.dump(dict(files=store.history.pins(files), panels=TEST, starts=48), output,
                  sort_keys=True, indent=2)
        output.write("\n")


def run(develop):
    skill, files = inputs()
    destination = ROOT/("development.json.gz" if develop else "transfer.json.gz")
    assert not destination.exists()
    if not develop:
        locked = json.loads(LOCK.read_bytes())
        assert locked["files"] == store.history.pins(locked["files"])
        assert locked["panels"] == json.loads(json.dumps(TEST)) and locked["starts"] == 48
        files.add(LOCK)
    rows = []
    with match.native(files) as court:
        for folder, labels in (DEV if develop else TEST).items():
            for label in labels:
                group = [trial(court, skill, case, develop)
                         for case in offers(folder, label, 24 if develop else 48, files)]
                rows.extend(group)
                print(folder, label, len(group),
                      {name: sum(r["results"][name]["grades"][0]["win"] for r in group)
                       for name in ("archive", "low")}, round(store.history.cpu(), 1), flush=True)
        checks = court.checks
    store.save(destination, files, rows=rows, checks=checks)


if __name__ == "__main__":
    sys.setrecursionlimit(8500)
    {"development": lambda: run(True), "lock": lock, "transfer": lambda: run(False)}[sys.argv[1]]()
