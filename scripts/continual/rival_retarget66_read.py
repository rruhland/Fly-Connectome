"""CL2066. Read incoming optical histories before updating either residual map."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import packet_revision as revision, rival_retarget66 as player
from .rival_retarget66 import transit, K
from .rival_reversal_encoder import pins, games

ROOT = Path("artifacts/cl2066_rival_retarget")
PLAN = ROOT/"PROTOCOL.md"
SOURCE = {"earlier": ROOT.parent/"cl2017_rival_guarded", "next": ROOT.parent/"cl2017_rival_guarded",
          "carry": ROOT.parent/"cl2028_rival_fresh"}
PRACTICE = ROOT.parent/"cl909_intercept_games/carry/live-3.json.gz"
EVIDENCE = ROOT/"reading.json"
ROLES = ("archive", "fixed", "carry", "frozen", "cold", "raw", "standard", "timing", "full", "future")


def ordinary(f, data, length, gain):
    d, w = revision.change(data[0], data[K])
    df = gain*(w*d)
    return f+df if length <= 4 and np.any(df) and f[2]+df[2] > 0. else f


def offers(game, practice=False):
    offset = 0
    by_tick = {m["cue"]:m for m in game.get("trials", []) if "cue" in m}
    for i, p in enumerate(game["points"]):
        obs = p["obs"]
        calls = [r for r in game["requests"] if offset <= r["tick"] < offset+len(obs)]
        for j, r in enumerate(calls):
            at = r["tick"]
            b = by_tick.get(at, {})
            branch = b.get("branch", "wait") if j else "opening"
            if not practice and (branch not in ("wait", "rejoin") or b.get("trigger") is not None):
                continue
            t = at-offset
            end = min(t+46, r.get("recovery", at+46)-offset)
            packets = [v[1] for v in obs[t:end]]
            yield i, j, branch, np.asarray(r["choice"]["f"]), packets, r, p
        offset += len(obs)


def acquire(games):
    corrected, standard = transit.Readout(), transit.Readout()
    for g in games:
        for _, _, _, f, packets, _, _ in offers(g, True):
            now, old = player.Observation(f), transit.Episode(standard, f)
            for x in packets:
                now.read(x)
                if old.target is None:
                    old.read(x)
            now.teach(corrected)
    return corrected, standard


def history(stream, prior, old):
    warm, cold, standard = deepcopy(prior), transit.Readout(), deepcopy(old)
    evidence = []
    for i, game in enumerate(stream):
        ready = -1
        for p, j, branch, f, data, req, point in offers(game):
            now, previous = player.Observation(f), transit.Episode(standard, f)
            before = warm.n
            tick = req["tick"]
            assert ready < tick and len(data) > K
            rev = req["revision"]
            active = ordinary(f, data, rev["length"], rev["gain"])
            proposals = dict(carry=None, frozen=None, cold=None, raw=None, standard=None)
            for k, packet in enumerate(data):
                key = now.read(packet)
                if k == K and key is not None:
                    proposals.update(carry=warm.predict(key), frozen=prior.predict(key),
                                     cold=cold.predict(key), raw=key[0])
                if previous.target is None:
                    estimate = previous.read(packet)
                    if k == K:
                        proposals["standard"] = estimate
                ready = tick+k
            wrote = now.teach(warm)
            assert now.teach(cold) == wrote
            teacher = None if now.target is None else now.target[1]
            assert warm.n == prior.n+cold.n
            result = point["placements"]["delivered"][j]
            evidence.append(dict(index=[i, p, j], branch=branch, before=before, write=wrote,
                    time=tick, f=f.tolist(), fixed=active.tolist(), original_win=result["near_landed"],
                    estimates={k:v.tolist() if v is not None else None for k,v in proposals.items()},
                    teacher=None if teacher is None else teacher.tolist(),
                    observed=None if teacher is None else now.target[0]))
    return evidence


def metrics(rows):
    observed = [r for r in rows if r["teacher"] is not None]
    def compare(group):
        if not group:
            return {}
        result = {}
        for name in ("fixed", *group[0]["estimates"]):
            # Count missing proposals at their actual fallback.
            def value(r):
                return r["estimates"].get(name) or r["fixed"]
            dist = np.abs([np.subtract(value(r), r["teacher"]) for r in group])
            result[name] = dict(mae=dist.mean(0).tolist(), missing=sum(
                name != "fixed" and r["estimates"][name] is None for r in group))
        return result
    return dict(n=len(rows), visible=len(observed), updates=sum(r["write"] for r in rows),
                after_wins=sum(r["write"] and r["original_win"] for r in rows),
                after_losses=sum(r["write"] and not r["original_win"] for r in rows),
                total=compare(observed), early=compare(observed[:5]),
                misses=compare([r for r in observed if not r["original_win"]]))


def run():
    files = {Path(__file__), PRACTICE, PLAN, Path(games.__code__.co_filename),
             *[Path(m.__file__) for m in (player, transit, transit.cam, revision, revision.flight)]}
    learned = acquire(json.loads(gzip.decompress(PRACTICE.read_bytes()))["games"])
    panels = {k:history(games(folder, k, files), *learned) for k, folder in SOURCE.items()}
    scores = {k:metrics(rows) for k,rows in panels.items()}
    combined = metrics([r for rows in panels.values() for r in rows])
    assert combined["n"] == 200
    mae = combined["total"]
    improve = all(mae["carry"]["mae"][axis] <= .90*mae["fixed"]["mae"][axis] for axis in (1, 2))
    report = dict(practice=[m.n for m in learned], panels=panels, scores=scores,
                  combined=combined, pass_forecast=improve, pins=pins(files), cpu=process_time())
    with EVIDENCE.open("x") as f:
        json.dump(report, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(report["practice"], combined["visible"], improve, combined["total"], report["cpu"])


if __name__ == "__main__":
    run()
