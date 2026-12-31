"""CL2022. Test acquired optical interpolation at the same archived incoming cues."""
from pathlib import Path
from hashlib import sha256
from time import thread_time_ns
import sys

import numpy as np

from . import rival_patch as player
from . import rally_reuse_screen as base

ROOT = Path("artifacts/cl2022_rival_patch")
PLAN = ROOT / "PROTOCOL.md"
LOCK = "30cec630a3fd8da76eacef7ad41c772865b243571d714154c0a02c672b51ab19"


def replay(policy, track, role, forecast, limits, branch, gain, inward):
    # Use only the cue and the fourth subsequent packet from the public track.
    # All action differences remain in the incoming portion of the assist.
    start = thread_time_ns()
    actor = player.Return(policy, forecast, track[0][3], limits, branch, role, gain, inward)
    tape = np.array([actor.issue(track[k][1] if k in (0, 4) else None) for k in range(46)])
    elapsed = (thread_time_ns() - start) / 1000
    return tape, actor.info, actor.after, elapsed


def issue(memory, p, t, m, limits, branch):
    revision = m["r"]["revision"]
    length = 0
    for row in reversed(p["obs"][:t+1]):
        if row[1] is None or row[1][4] >= -.85:
            break
        length += 1
    assert revision["length"] == length
    f = np.asarray(m["r"]["choice"]["f"])
    track = p["obs"][t:t+5]
    assert len(track) == 5
    return {role: replay(memory, track, role, f, limits, branch, revision["gain"], length)
            for role in player.ROLES}


def guard(court, state, result):
    g = result["grades"][0]
    count = min(46, len(result["q"]))
    if g["hit"]:
        # Exact native substeps. Ceil on floating seconds can include a
        # post-contact encoder sample on contacts at a command boundary.
        count = min(count, (round(g["approach"][0] * 480) + 7) // 8)
    _, reason, q = court.advance(state, state, np.asarray(result["tape"])[:count])
    if not reason:
        np.testing.assert_allclose(q[:count], result["q"][:count], rtol=0., atol=1.e-7)
    return dict(count=count, reason=reason)


def compare(court, cases, optics):
    from . import rival_symmetry_match as match
    bank = base.bank()
    memory = None
    result = []
    skipped = []
    for (_, _, state), p, t, m, _ in cases:
        trial = m["trial"] or {}
        branch = trial.get("branch", "wait") if m["j"] else "opening"
        index = [m["i"], m["p"], m["j"]]
        award = p["placements"]["delivered"][m["j"]]
        if not player.eligible(branch, trial.get("trigger")):
            skipped.append(dict(index=index, branch=branch, win=award["near_landed"]))
            continue
        home = np.array(p["obs"][0][3])[:5]
        if memory is None:
            memory = player.Memory.acquire(optics.Arm(), *bank, home)
        np.testing.assert_array_equal(home, memory.home)
        actions = issue(memory, p, t, m, court.limits, branch)
        n = match.check_start(p, m, t)
        assert n > 4
        np.testing.assert_allclose(actions["stock"][0][:n],
                                   np.asarray(p["actions"][t:t+n])[:, :5], rtol=0., atol=1e-8,
                                   err_msg=str((index, branch)))
        actors = {k: match.env.fixed(u[0]) for k, u in actions.items()}
        rows = court.run(state, actors)
        stock = rows["stock"]
        np.testing.assert_allclose(stock["q"][:n], [o[2][:5] for o in p["obs"][t:t+n]][:len(stock["q"])],
                                   rtol=0., atol=1e-7)
        g = stock["grades"][0]
        assert (g["hit"], g["win"]) == (bool(award["near_contact"]), award["near_landed"]), index
        guards = {k: guard(court, state, r) for k, r in rows.items()}
        data = dict(index=index, branch=branch, n=n, f=m["r"]["choice"]["f"],
                    cue=actions["stock"][1], revision=actions["stock"][2],
                    microseconds={k: a[-1] for k, a in actions.items()},
                    guard=guards, results=rows)
        result.append(data)
        wins = [int(x["grades"][0]["win"]) for x in rows.values()]
        if not all(wins) or len(result) % 20 == 0:
            print(len(result), index, branch, wins, round(match.env.cpu(), 1), flush=True)
    return result, skipped


def run(panel):
    from scripts.experimental import tt1065_rotary_transfer as optics
    from . import rival_symmetry_match as match
    from . import rival_pressure_compare as panels
    assert __debug__ and sha256(PLAN.read_bytes()).hexdigest() == LOCK
    assert panel in ("earlier", "next")
    path = ROOT / f"{panel}.json.gz"
    assert not path.exists()
    modules = (player, player.motor, player.revision, player.revision.cam, player.revision.flight,
               base, optics, match, panels, panels.newer, match.witness, match.history)
    files = {PLAN, Path(__file__), Path(player.motor.ramp.__code__.co_filename), optics.MODEL,
             *base.TRAIN, *(Path(m.__file__) for m in modules)}
    if panel == "next":
        earlier = ROOT / "earlier.json.gz"
        old = match.env.read(earlier)
        assert old["pins"] == match.pins(old["pins"])
        files.add(earlier)
    with match.native(files) as court:
        rows, skipped = compare(court, panels.examples(panel, files), optics)
        assert len([r for r in rows if not r["index"][2]]) == 24
        print(panel, len(rows), len(skipped), court.checks, flush=True)
        match.store(path, files, rows=rows, skipped=skipped, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    run(sys.argv[1])
