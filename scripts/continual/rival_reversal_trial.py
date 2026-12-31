"""CL2034 isolated matched starts. Simulation states stay outside the motor."""
from pathlib import Path
import json
import sys

import numpy as np

from . import rival_reversal_encoder as enc, rival_patch_trial as patch
from .rival_reversal_encoder import arm, ROOT, ARCHIVE, pins

PRACTICE = ROOT / "practice.json.gz"
POLICY = ROOT / "movement.json"
SPEC = ROOT / "PRACTICE.md"


class Ordinary:
    """The original CL908 memory, without CL2022 optical compensation."""
    def __init__(self):
        self.keys = (*patch.base.bank(), None)
        self.home = None

    def decode(self, f, ref, limits, role):
        assert role == "stock"
        return patch.player.motor.read(self.keys, f, self.home, limits), None

    def tape(self, p, t, m, limits):
        self.home = np.array(p["obs"][0][3][:5])
        rev = m["r"]["revision"]
        f = np.asarray(m["r"]["choice"]["f"])
        tape, *_ = patch.replay(self, p["obs"][t:t+5], "stock", f, limits, "rejoin",
                                 rev["gain"], rev["length"])
        return tape


def cases(match, folder, panel, files):
    paths = [folder / f"{panel}-{i}.json.gz" for i in range(24)]
    output = folder / f"{panel}.json"
    cuts = folder / f"cuts-{panel}.npz"
    files.update(paths)
    return match.witness.examples(paths, output, cuts, files)


def prepare(match, court, panel, files):
    folder = ARCHIVE if panel != "carry" else ROOT.parent / "cl2028_rival_fresh"
    if panel == "carry":
        from . import rival_reversal_lock as gate
        gate.check(files)
    records = enc.evaluate(folder, panel, files)
    if panel != "carry":
        path = ROOT / f"encoder-{panel}.json"
        files.add(path)
        assert records == json.loads(path.read_bytes())["rows"]
    bank = Ordinary()
    lookup = {tuple(r["index"]): r for r in records}
    for (_, _, state), p, t, m, _ in cases(match, folder, panel, files):
        trial = m["trial"] or {}
        if trial.get("branch") != "rejoin":
            continue
        row = lookup.pop((m["i"], m["p"], m["j"]))
        if row["pending"] is not None:
            yield row, None, None
            continue
        n = match.check_start(p, m, t)
        assert n > 4
        tape = bank.tape(p, t, m, court.limits)
        np.testing.assert_allclose(tape[:n], np.asarray(p["actions"][t:t+n])[:, :5],
                                   rtol=0., atol=1.e-8, err_msg=str(row["index"]))
        row.update(n=n, f=m["r"]["choice"]["f"])
        yield row, state, (tape, p, t)
    assert not lookup


def moves(row, tape, proposals, practice):
    start = arm.tick(row["f"])
    side = np.sign(row["f"][0])
    weights = row["sample"]["strength"]
    candidates = {}
    for key, delta in proposals.items():
        change = weights["carry" if practice else key] * delta
        if key == "elbow":
            change = change * np.array([0., 0., 1., 0., 0.])
        result = np.array([arm.command(u, k, start, change, side) for k, u in enumerate(tape)])
        if not np.array_equal(result, tape):
            assert start < row["n"], row["index"]
            np.testing.assert_array_equal(result[:start], tape[:start])
        candidates[key] = result
    return candidates


def run_unique(match, court, state, candidates):
    mapping = {}
    representatives = {}
    for key, u in candidates.items():
        mapping[key] = representatives.setdefault(u.tobytes(), key)
    actors = {name: match.env.fixed(candidates[name]) for name in representatives.values()}
    outcomes = court.run(state, actors)
    return outcomes, mapping


def compare(match, court, panel, files, policy=None):
    practice = policy is None
    probes = {str(i): u for i, u in enumerate(arm.probes())} if practice else dict.fromkeys(arm.ROLES, policy)
    source = "0" if practice else "stock"
    rows, skipped = [], []
    for row, state, evidence in prepare(match, court, panel, files):
        if state is None:
            skipped.append(row)
            continue
        if practice and not row["sample"]["strength"]["constant"]:
            continue
        tape, p, t = evidence
        candidates = moves(row, tape, probes, practice)
        outputs, mapping = run_unique(match, court, state, candidates)
        stock = outputs[source]
        n = min(len(stock["q"]), row["n"])
        np.testing.assert_allclose(stock["q"][:n], [o[2][:5] for o in p["obs"][t:t+n]],
                                   rtol=0., atol=1.e-7)
        grade = stock["grades"][0]
        assert (grade["hit"], grade["win"]) == (row["gap"] is not None, row["nominal"]), row["index"]
        if practice:
            row["grades"] = [[int(g["win"]) for g in outputs[v]["grades"]] for v in mapping.values()]
        else:
            row["results"] = outputs
            row["mapping"] = mapping
            row["guards"] = {key: patch.guard(court, state, value) for key, value in outputs.items()}
        rows.append(row)
        print(row["index"], len(outputs), sum(r["grades"][0]["win"] for r in outputs.values()),
              round(match.env.cpu(), 1), flush=True)
    return rows, skipped


def select(rows, omit=None):
    probes = arm.probes()
    score = np.zeros(len(probes))
    for row in rows:
        if row["index"][0] == omit:
            continue
        x = np.array(row["grades"])
        stable = x.min(1)
        score += 4*x[:, 0] + 2*stable + x.sum(1)
        score -= 5*((x[0, 0]-x[:, 0]).clip(0) + (stable[0]-stable).clip(0))
    return int(np.lexsort((np.arange(len(score)), np.linalg.norm(probes, axis=1), -score))[0])


def acquire(match, rows):
    best = select(rows)
    def outcome(r, i):
        return r["grades"][i]
    held = [dict(index=r["index"], stock=outcome(r, 0), fit=outcome(r, best),
                 without=outcome(r, select(rows, r["index"][0]))) for r in rows]
    return dict(choice=best, direction=arm.probes()[best].tolist(), practice=held,
                pins=pins([PRACTICE, Path(__file__), SPEC]))


def run(panel):
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(7800)
    practice = panel == "practice"
    if panel not in ("practice", "earlier", "next", "carry"):
        raise ValueError(panel)
    path = PRACTICE if practice else ROOT / f"{panel}.json.gz"
    assert not path.exists()
    files = {Path(__file__), SPEC, *patch.base.TRAIN, *[Path(m.__file__) for m in
        (patch, patch.player, patch.player.motor, patch.player.revision, patch.player.revision.cam,
         patch.player.revision.flight, patch.base, match, match.witness, match.history)],
         Path(patch.player.motor.ramp.__code__.co_filename)}
    policy = None
    if not practice:
        record = json.loads(POLICY.read_bytes())
        assert pins(record["pins"]) == record["pins"]
        files.update([POLICY, PRACTICE])
        policy = np.array(record["direction"])
    with match.native(files) as court:
        rows, skipped = compare(match, court, "earlier" if practice else panel, files, policy)
        match.store(path, files, rows=rows, skipped=skipped, checks=court.checks)
    if practice:
        result = acquire(match, rows)
        with POLICY.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(result)


if __name__ == "__main__":
    run(sys.argv[1])
