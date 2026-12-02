"""Measure how bounded practice transfers to actual regulation-table landing regions."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from . import tt211_open_short_scaffold as short
from .tt4_arena import TABLE_HALF_LENGTH, TABLE_HALF_WIDTH
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt111_course_report import paired_delta

ROOT = Path("artifacts/tt245_bounded_transfer")
PLAN = ROOT / "protocol.json"
SOURCES = {"before": short.START, "active": short.LIVE}
WIDTH_CELLS = 4
DEPTH_CELLS = 3


def deliveries(row):
    offers = [d for d in row["placements"]["delivered"] if d["near_bounce"]]
    if len(offers) != row["score"]["opponent"] or sum(bool(d["near_landed"]) for d in offers) != row["score"]["learner"]:
        raise ValueError("Physical deliveries do not match both referee scores")
    return offers


def landing(offer):
    return np.asarray(offer["near_bounce"]["location"][:2], dtype=float)


def cell(xy):
    x, y = xy
    if abs(x) > TABLE_HALF_WIDTH or y < -TABLE_HALF_LENGTH or y > 0:
        return "edge_contact_outside_rectangle"
    i = min(WIDTH_CELLS - 1, int((x + TABLE_HALF_WIDTH) * WIDTH_CELLS / (2 * TABLE_HALF_WIDTH)))
    j = min(DEPTH_CELLS - 1, int(-y * DEPTH_CELLS / TABLE_HALF_LENGTH))
    return f"{i},{j}"


def fingerprint(offer):
    return digest_json([offer["far_contact"], offer["near_bounce"]])


def footprint():
    doc = _read(short.LIVE)
    if len(doc["rows"]) != 32 or doc["carry_sha256"] != _hash(short.START):
        raise ValueError("Need the same learner before and after the bounded practice")
    positions = np.asarray([landing(o) for r in doc["rows"] for o in deliveries(r)])
    hull = ConvexHull(positions)
    return hull, dict(
        rows=len(doc["rows"]), actual_receives=len(positions), polygon=positions[hull.vertices].tolist(),
        fraction_of_half_table=hull.volume / (2 * TABLE_HALF_WIDTH * TABLE_HALF_LENGTH),
    )


def sector(xy, hull):
    return "within_practice_hull" if np.all(hull.equations[:, :2] @ xy + hull.equations[:, 2] <= 1e-9) else "outside_practice_hull"


def metrics(rows, hull):
    cells = {f"{i},{j}": Counter() for i in range(WIDTH_CELLS) for j in range(DEPTH_CELLS)}
    release_ids = {k: set() for k in cells}
    cells["edge_contact_outside_rectangle"] = Counter()
    release_ids["edge_contact_outside_rectangle"] = set()
    by_sector = {}
    scores = []
    for row in rows:
        if audit(row["events"], opening_side=1) != row["score"]:
            raise ValueError("Referee recount failed")
        scores.append(row["score"]["learner"])
        for leg, offer in enumerate(deliveries(row)):
            xy = landing(offer)
            k = cell(xy)
            release_ids[k].add(row["shot"]["id"])
            for bucket in (cells[k], by_sector.setdefault(sector(xy, hull), Counter())):
                bucket["offered"] += 1
                bucket["paid"] += bool(offer["near_landed"])
                if leg == 0:
                    bucket["opening_offered"] += 1
                    bucket["opening_paid"] += bool(offer["near_landed"])
    for k, v in cells.items():
        v["distinct_launches"] = len(release_ids[k])
    qualified = [k for k, v in cells.items() if k != "edge_contact_outside_rectangle"
                 and v["distinct_launches"] >= 5 and v["paid"] >= .90 * v["offered"]]
    return dict(
        games=len(scores), own=sum(scores), far=sum(r["score"]["opponent"] for r in rows),
        median=float(np.median(scores)), zero=scores.count(0), longest=max(scores),
        at_least={str(n): sum(s >= n for s in scores) for n in (1, 5, 15, 30, 100)},
        by_actual_table_bounce=cells, by_added_practice_footprint=by_sector,
        cells_at_90_percent_and_5_distinct_launches=qualified,
        no_official_first_ball=sum(not deliveries(r) for r in rows),
    )


def compare(a, b, hull):
    exact = {}
    for r, s in zip(a, b, strict=True):
        if r["shot"] != s["shot"]:
            raise ValueError("Measured release mismatch")
        index = {fingerprint(x): x for x in deliveries(r)}
        for o in deliveries(s):
            other = index.get(fingerprint(o))
            if other is not None:
                outcome = f"{int(bool(other['near_landed']))}_to_{int(bool(o['near_landed']))}"
                exact.setdefault(sector(landing(o), hull), Counter())[outcome] += 1
    return dict(exact=exact, paired_own=paired_delta(
        [s["score"]["learner"] - r["score"]["learner"] for r, s in zip(a, b, strict=True)]
    ))


def seal(roster):
    from . import tt243_full_table_opponent as wide

    cards = _read(roster)["assessment"]
    if len(cards) != 12 or len({c["id"] for c in cards}) != len(cards):
        raise ValueError("Expected twelve distinct assigned physical launches")
    for doc in (_read(v) for v in SOURCES.values()):
        if {r["shot"]["id"] for r in doc["rows"]} & {c["id"] for c in cards}:
            raise ValueError("Initial practice release leaked into transfer assessment")
    hull, geometry = footprint()
    p = dict(
        assessment=cards, practice=cards, wide_roster=_hash(roster),
        opponent_source=_hash(Path(wide.__file__)), hull=geometry,
        starting_tapes={k: _hash(v) for k, v in SOURCES.items()},
        starting_arrays={k: _hash(short.weights(v)) for k, v in SOURCES.items()},
        comparison="Same original arm, RGB and actions. Compare before vs after 32 bounded games on fresh full-table streams. Then compare active vs frozen at the attained post-32 state on these same assigned streams. Practice history before the additional 32 games is shared. Later physical trajectories can differ. The area outside the convex hull is outside these 32 games, not necessarily all earlier demonstrations. The 12 launches give a pilot; all zeroes count, including no legal far opening. Whole-game scores and exact shared opportunities are separate. Evaluation geometry never enters the actor.",
        interpretation="For a later consistency claim, require median at least 15 own returns and at least 80 percent of all assigned starts reaching five on each of two independent 24-or-more-launch panels. For measured breadth, at least nine of twelve equal-area cells each need 90 percent actual returns on offers from at least five distinct recorded launches; report all cells and margins. Count every legal delivery, including mechanically unreturnable ones, and report repeat streams separately. A 100-return uninterrupted witness is a separate goal. These are working thresholds.",
        bounded_reference=metrics(_read(short.LIVE)["rows"], hull),
    )
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError("Existing assignment differs")
    _write(PLAN, p)


def run(role, feeds):
    from . import tt243_full_table_opponent as wide

    p = _read(PLAN)
    src = SOURCES[role]
    if (_hash(src) != p["starting_tapes"][role] or _hash(short.weights(src)) != p["starting_arrays"][role]
            or _hash(Path(wide.__file__)) != p["opponent_source"]):
        raise ValueError("Source has changed")
    out = ROOT / (role + ".json.gz")
    a = argparse.Namespace(deck="practice" if role == "active" else "assessment",
                           n=len(p["assessment"]), mode="live" if role == "active" else "frozen",
                           cap=240, feeds=feeds, resume=out.exists())
    from . import tt243_full_table as game
    game.evaluate(a, src, PLAN, out)


def report(frozen):
    from . import tt243_full_table_opponent as wide

    cards = _read(PLAN)["assessment"]
    paths = {"before": ROOT / "before.json.gz", "after": frozen, "active": ROOT / "active.json.gz"}
    hull, geom = footprint()
    cohorts = {}
    for role, path in paths.items():
        doc = _read(path)
        src = short.START if role == "before" else short.LIVE
        if doc["cards"] != cards or len(doc["rows"]) != len(cards) or doc["carry_sha256"] != _hash(src):
            raise ValueError("Wrong or unfinished course")
        prior = _read(src)["rows"][-1]["memory"]["after"]
        for c, r in zip(cards, doc["rows"], strict=True):
            if prior != r["memory"]["before"] or role != "active" and prior != r["memory"]["after"]:
                raise ValueError("Wrong online memory history")
            prior = r["memory"]["after"]
            for i, req in enumerate(r["placements"]["requested"]):
                if req["draw"] != wide.PROFILE or req["target"] != wide.draw(c, i).tolist():
                    raise ValueError("Opponent stream mismatch")
        cohorts[role] = doc["rows"]
    _write(ROOT / "results.json", dict(
        files={k: _hash(v) for k, v in paths.items()}, bounded_footprint=geom,
        groups={k: metrics(rows, hull) for k, rows in cohorts.items()},
        transfer=compare(cohorts["before"], cohorts["after"], hull),
        online=compare(cohorts["after"], cohorts["active"], hull),
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reference", "seal", "before", "active", "report"))
    p.add_argument("--roster", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    a = p.parse_args()
    if a.stage == "reference":
        hull, geom = footprint()
        _write(ROOT / "bounded.json", dict(footprint=geom, reference=metrics(_read(short.LIVE)["rows"], hull)))
    elif a.stage == "seal":
        seal(a.roster)
    elif a.stage == "report":
        report(a.frozen)
    else:
        run(a.stage, a.feeds)
