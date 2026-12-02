"""Audit successive physical table bounces and missed returns in existing held points."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt358_full_coverage as coverage
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path("artifacts/tt367_opponent_variation")


def describe(values):
    return dict(zip(("minimum", "p10", "median", "p90", "maximum"),
                    np.quantile(values, [0, .1, .5, .9, 1]).tolist(), strict=True))


def summarize(games):
    openings = Counter()
    changes = []
    switched, repeated = Counter(), Counter()
    width = []
    pairs = []
    for game in games:
        offers = game["offers"]
        if not offers:
            continue
        openings["paid" if offers[0]["paid"] else "miss"] += 1
        if len(offers) >= 5:
            width.append(max(o["x"] for o in offers) - min(o["x"] for o in offers))
        previous = offers[:-1]
        for before, after in zip(previous, offers[1:], strict=True):
            if after["leg"] != before["leg"] + 1 or not before["paid"]:
                raise ValueError("Broken rally")
            delta = after["x"] - before["x"]
            changes.append(abs(delta))
            if before["x"] * after["x"] < 0:
                switched["paid" if after["paid"] else "miss"] += 1
            else:
                repeated["paid" if after["paid"] else "miss"] += 1
            pairs.append(dict(game=game["id"], lateral_change=delta, paid=after["paid"]))
    def band(lo, hi):
        rows = [p for p in pairs if lo <= abs(p["lateral_change"]) < hi]
        return dict(offers=len(rows), paid=sum(p["paid"] for p in rows), starts=len({p["game"] for p in rows}))
    flat = [o for g in games for o in g["offers"]]
    return dict(starts=len(games), scored=len(flat), paid=sum(o["paid"] for o in flat),
                measured_x_m=describe([o["x"] for o in flat]), measured_y_m=describe([o["y"] for o in flat]),
                opening=dict(openings), later_absolute_dx_m=describe(changes), later_side_switched=dict(switched),
                later_same_side=dict(repeated), step_under_15cm=band(0,.15), step_15_to_35cm=band(.15,.35),
                step_at_least_35cm=band(.35,np.inf), games_with_five_offers=len(width),
                within_game_lateral_span_five_or_more_m=describe(width))


def run():
    old = _read(coverage.OLD)
    sources = {Path(k): ("ordinary", v["tape"]) for k,v in old["inputs"].items()}
    latest = _read(coverage.ROOT / "results.json")
    for role, group in (("ordinary-entry", "ordinary"), ("frozen", "occasional_high")):
        path = coverage.active.tape(role)
        sources[path] = group, latest["new_sources"][str(path)]
    games = []
    for path, (law, digest) in sources.items():
        if _hash(path) != digest:
            raise ValueError("Changed original game")
        for row in _read(path)["rows"]:
            offers = []
            for o in row["placements"]["delivered"]:
                x, y, _ = o["near_bounce"]["location"]
                if o["near_bounce"]["kind"] != "legal_return" or o["near_bounce"]["side"] != -1:
                    raise ValueError("No actual referee-scored far delivery")
                offers.append(dict(leg=o["leg"], x=x, y=y, paid=o["near_landed"]))
            if len(offers) != row["score"]["opponent"] or sum(o["paid"] for o in offers) != row["score"]["learner"]:
                raise ValueError("Missing a scored ball")
            games.append(dict(id=row["shot"]["id"], law=law, offers=offers))
    expected = latest["pooled_frozen_across_laws"]
    if len({g["id"] for g in games}) != expected["starts"] or sum(len(g["offers"]) for g in games) != expected["scored_offers"]:
        raise ValueError("Frozen pool drift")
    ROOT.mkdir(exist_ok=True, parents=True)
    _write(ROOT / "results.json", dict(sources={str(k):v[1] for k,v in sources.items()}, games=games,
           summary={law:summarize([g for g in games if g["law"] == law]) for law in ("ordinary","occasional_high")},
           audited_far_failures={"source":str(coverage.ROOT / "results.json"),"events":expected["undelivered"]}))


if __name__ == "__main__":
    run()
