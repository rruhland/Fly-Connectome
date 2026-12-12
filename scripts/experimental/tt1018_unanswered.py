"""Retry only TT1016's two unanswered legal feeds using TT467 after normal search."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1016_second_option as trial
from . import tt286_expanded_flight_audit as audit
from . import tt462_streak_witness as native
from . import tt467_defensive_reply as defense
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt1018_unanswered")
G = trial.G


@contextmanager
def rescue(leg, log):
    """Leave every existing physical commitment in force, including TT478 repairs."""
    original = defense.Native.advance

    def advance(p):
        previous = len(p.reports)
        original(p)
        if (not p.requests or p.requests[-1]["leg"] != leg or p.stroke is not None
                or p.reception != p.arena.contacts or p.arena._last_hitter != 1
                or p.arena.velocity[1] <= .32 or len(p.reports) == previous):
            return
        req = p.requests[-1]
        if req["selected_index"] is not None:
            return
        # Search the ordinary fallback only, with lateral aim unchanged and
        # the same timed physical patch test as core. Preserve the first draw.
        last = req["portfolio"][-1]
        if last["sector"] != "core":
            raise ValueError("Missing TT817 core fallback")
        first = req["target"]
        req["target"] = last["target"]
        try:
            note = defense.choose(p)
        finally:
            req["target"] = first
        log.append(note)
        if note["accepted"]:
            req.update(selected_index=last["rank"], selected_sector="core", selected_target=last["target"],
                       commit_time_s=note["time"], defensive=True)
    with patch.object(defense.Native, "advance", advance):
        yield


def replay(court, point):
    started = process_time()
    leg = point["offers"]
    paid_index = max(i for i, e in enumerate(point["events"]) if e["kind"] == "legal_return" and e["side"] == 1)
    paid = point["events"][paid_index]
    steps = int(np.ceil(paid["time"] / court.control_dt - 1e-8))
    log, actions = [], []
    court.launch(point["shot"], card=point["card"])
    court.partner.reset(seed=point["card"]["seed"])
    trace = audit.active.Trace(court)
    with rescue(leg, log), patch.object(court, "_contacts", trace.capture):
        for i in range(steps + 360):
            command = point["actions"][i] if i < steps else [0.] * len(court.joints)
            actions.append(command)
            _, _, done, truncated, _ = court.exchange(command, native.motor.MP.FAR_COMMAND)
            if done or truncated:
                break
            if court.rival_returns > leg and court._last_hitter == 1:
                break
        else:
            raise ValueError("No resolved physical reply within six seconds")
    events, placements = court.events, court.point_placements()
    if (digest_json(events[:paid_index+1]) != digest_json(point["events"][:paid_index+1])
            or digest_json(actions[:steps]) != digest_json(point["actions"][:steps])):
        raise ValueError("The originally earned feed changed")
    old, new = point["placements"]["requested"][leg], placements["requested"][leg]
    if any(old[k] != new[k] for k in ("time_s", "carriage", "observed_ball", "observed_incoming",
                                      "observed_spin", "portfolio", "target")):
        raise ValueError("Physical arrival, carriage or request changed")
    offer = next((d for d in placements["delivered"] if d["leg"] == leg), None)
    support = None
    if offer is not None:
        if not new.get("defensive") or new["commit_time_s"] >= offer["far_contact"]["time"]:
            raise ValueError("No accepted pre-contact defensive stroke")
        path = audit.timed_path(trace, offer, events)
        support = court.partner.atlas.screen(path)
    return dict(id=point["card"]["id"], leg=leg, prefix_controls=steps, award=paid,
                events=events, placements=placements, actions=actions, attempts=log,
                delivered=bool(offer), support=support, cpu_s=process_time()-started)


def run():
    ROOT.mkdir(exist_ok=True)
    src = trial.ROOT / "early.json"
    saved = _read(src)
    files = [trial.ROOT / f"early-{i:02}.json.gz" for i in trial.INDICES]
    if [_hash(f) for f in files] != saved["files"]:
        raise ValueError("TT1016 tapes changed")
    points = [pt for f in files for pt in _read(f)["points"] if pt["reason"] == "opponent_miss"]
    if len(points) != saved["coverage"]["legal"] - saved["coverage"]["answered"]:
        raise ValueError("Incomplete failure census")
    inputs = [Path(m.__file__) for m in (trial, audit, defense, native, G.S.C.NEAR.local.partner)]
    inputs += [Path(__file__), src, trial.PLAN]
    plan = dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in inputs},
                cases=[[p["card"]["id"], p["offers"]] for p in points],
                method="Every TT1016 unanswered earned shot. Exact commands up to and including the "
                       "original award, then hold the existing arm reference. Only for that leg, after "
                       "TT478 and the normal TT1016 searches fail, let TT467 try the uncommitted "
                       "ordinary aim under TT256 timing. Measure legal replies and actual timed "
                       "crossings separately. Keep original statistics. No learner or online score.")
    _write(ROOT / "protocol.json", plan)
    ready = _read(G.S.C.NEAR.source.PLAN)["ready"]
    rows = []
    with (G.S.C.speed.fast_court(), native.court(ready) as (court, _),
          G.S.C.NEAR.local.partner.enabled([]), trial.course(court)):
        for point in points:
            row = replay(court, point)
            print(row["id"], round(row["cpu_s"], 2), row["delivered"], bool(row["support"]),
                  [(s["windows"], s.get("native_legal_outward_bounce")) for s in row["attempts"]], flush=True)
            rows.append(row)
    _write(ROOT / "raw.json.gz", rows)
    _write(ROOT / "summary.json", dict(protocol=_hash(ROOT / "protocol.json"), raw=_hash(ROOT / "raw.json.gz"),
        results=[{k: r[k] for k in ("id", "leg", "prefix_controls", "delivered", "support", "attempts", "cpu_s")}
                 for r in rows]))


if __name__ == "__main__":
    run()
