"""CL2066. Reissue each matched approach and audit changed movement."""
from pathlib import Path
import sys

import numpy as np

from . import rival_retarget66_read as study
from . import rival_restore55_return as withdrawal, rival_floor_shadow as shadow
from . import rival_reversal_trial as archive
from .rival_retarget66_read import ROOT, player, ROLES
from .rival_clock38_history import checked


def path(panel):
    if panel not in study.SOURCE:
        raise ValueError(panel)
    return ROOT/f"motion-{panel}.json.gz"


def rates(memory, limits, point, t, metadata, sample):
    """Generate ordinary requests from the cue and +4 packets, before repayment."""
    trial = metadata["trial"] or {}
    branch = trial.get("branch", "wait")
    assert branch == sample["branch"] and trial.get("trigger") is None
    r = metadata["r"]
    data = point["obs"][t:t+player.K+1]
    f = np.array(sample["f"])
    assert r["choice"]["f"] == sample["f"]
    rev = r["revision"]
    arguments = rev["gain"], rev["length"]
    active = study.ordinary(f, [v[1] for v in data], rev["length"], rev["gain"])
    np.testing.assert_array_equal(active, sample["fixed"])
    def replay(kind):
        return archive.patch.replay(memory, data, "stock", f, limits, kind, *arguments)[0]
    ordinary = replay("wait")
    actions = dict(archive=replay(branch), fixed=ordinary)
    weights = {}
    for k in ROLES[2:]:
        g = sample["teacher"] if k == "future" else sample["estimates"][
            "carry" if k in ("timing", "full") else k]
        actions[k], weights[k] = player.revise(memory.keys, memory.home, limits, ordinary,
            active, None if g is None else np.asarray(g),
            full=k in ("full", "future"), time_only=k=="timing")
        np.testing.assert_array_equal(actions[k][:player.K], ordinary[:player.K])
    return actions, weights


def replay(court, match, memory, case, sample):
    (_, _, state), p, t, meta, _ = case
    index = [meta["i"], meta["p"], meta["j"]]
    assert index == sample["index"]
    n = match.check_start(p, meta, t)
    assert n > player.K
    memory.home = np.array(p["obs"][0][3][:5])
    tapes, weights = rates(memory, court.limits, p, t, meta, sample)
    np.testing.assert_allclose(tapes["archive"][:n], np.asarray(p["actions"][t:t+n])[:, :5],
                               rtol=0., atol=1.e-8)
    # Group only exactly identical requested streams and repayment policies.
    keys, roles, actors = {}, {}, {}
    for name, tape in tapes.items():
        policy = withdrawal.begin(sample["branch"], None, court.limits, memory.home)
        if name == "archive":
            policy = None
        key = (policy is not None, tape.tobytes())
        roles[name] = keys.setdefault(key, name)
        if roles[name] == name:
            def issue(k, q, ref, u=tape, repair=policy):
                if k >= 46:
                    return np.zeros(5)
                return u[k] if repair is None else repair.step(u[k], ref, u[k])
            actors[name] = issue
    out = court.run(state, actors)
    result = out["archive"]
    g = result["grades"][0]
    check = p["placements"]["delivered"][meta["j"]]
    assert (g["win"], g["hit"]) == (check["near_landed"], bool(check["near_contact"])), index
    count = min(n, len(result["q"]))
    np.testing.assert_allclose(result["q"][:count], [v[2][:5] for v in p["obs"][t:t+count]],
                               rtol=0., atol=1.e-7)
    np.testing.assert_allclose(result["tape"][:count], np.array(p["actions"][t:t+count])[:, :5],
                               rtol=0., atol=1.e-8)
    selected = {roles[name]:out[roles[name]] for name in ("fixed", "carry")}
    shadow.measure(court, state, selected, n)
    for name in ROLES[2:]:
        value = out[roles[name]]
        np.testing.assert_array_equal(value["tape"][:player.K], out[roles["fixed"]]["tape"][:player.K])
        grade = value["grades"][0]
        if grade["hit"]:
            assert grade["approach"][0]*60. > player.K
    return dict(index=index, branch=sample["branch"], matched=count, horizon=n,
                weights=weights, roles=roles, results=out)


def run(panel):
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(8000)
    destination = path(panel)
    assert not destination.exists()
    patch = archive.patch
    files = {Path(__file__), Path(checked.__code__.co_filename), *patch.base.TRAIN,
             Path(player.motor.ramp.__code__.co_filename), Path(player.handover.__code__.co_filename),
             *(Path(m.__file__) for m in (study, player, withdrawal, archive, shadow, match, match.witness,
                                          patch, patch.base, patch.player, player.motor))}
    readings = checked(study.EVIDENCE, files)
    samples = iter(readings["panels"][panel])
    memory = archive.Ordinary()
    rows, skipped = [], []
    with match.native(files) as court:
        for case in archive.cases(match, study.SOURCE[panel], panel, files):
            _, p, _, meta, _ = case
            b = meta["trial"] or {}
            name = b.get("branch", "wait") if meta["j"] else "opening"
            if name not in ("wait", "rejoin") or b.get("trigger") is not None:
                skipped.append(dict(index=[meta["i"], meta["p"], meta["j"]], branch=name,
                                    win=p["placements"]["delivered"][meta["j"]]["near_landed"]))
                continue
            r = replay(court, match, memory, case, next(samples))
            rows.append(r)
            if len(rows)%10 == 0 or len(rows) <= 2:
                print(panel, len(rows), court.checks, [sum(
                    s["results"][s["roles"][k]]["grades"][0]["win"] for s in rows) for k in ROLES],
                    round(match.env.cpu(), 1), flush=True)
        assert next(samples, None) is None
        match.store(destination, files, rows=rows, skipped=skipped, checks=court.checks)


if __name__ == "__main__":
    run(sys.argv[1])
