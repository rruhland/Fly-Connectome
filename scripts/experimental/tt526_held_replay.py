"""Independently reissue every changed opening award on the TT526 frozen exam."""
from unittest.mock import patch

import numpy as np

from . import tt462_streak_witness as witness
from . import tt526_online_return as course
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import guarded, verify_clearance
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


def check_point(arena, cad, point):
    arena.launch(point["shot"], card=point["card"])
    arena.partner.reset(seed=point["card"]["seed"])
    guarded(arena, cad)
    for index, command in enumerate(point["actions"]):
        _, _, done, capped, _ = arena.exchange(np.asarray(command), course.MP.FAR_COMMAND)
        if (done or capped) != (index + 1 == len(point["actions"])):
            raise ValueError("Terminal clock shifted in native replay")
    verify_clearance(arena)
    placements = arena.point_placements()
    if any(digest_json(a) != digest_json(b) for a, b in (
        (arena.events, point["events"]), (placements, point["placements"])
    )):
        raise ValueError("Physical replay disagreement")
    incoming = course.old.origin.arrival(arena.events, placements["delivered"][0])
    return incoming, dict(first=rally_outcomes(arena.events)[0], controls=len(point["actions"]),
                          clearance=arena.clearance_result(), events=digest_json(arena.events),
                          placements=digest_json(placements))


def main():
    roles = ("stock", "carried")
    src = {k: course.role_file("held", k) for k in roles}
    rows = {k: _read(src[k])["rows"] for k in roles}
    if any(len(v) != 12 for v in rows.values()):
        raise ValueError("Incomplete frozen exam")
    ready = _read(course.C.NEAR.source.PLAN)["ready"]
    changes = []
    openings = 0
    with (course.C.speed.fast_court(), witness.court(ready) as (arena, cad),
          course.C.NEAR.local.partner.enabled([]), patch.object(course.M.C.core, "draw", course.M.draw)):
        for stock, carried in zip(rows["stock"], rows["carried"], strict=True):
            if stock["id"] != carried["id"]:
                raise ValueError("Mismatched exam allocation")
            # Follow unplayed feeds through to the first official opportunity.
            for a, b in zip(stock["points"], carried["points"]):
                if (a["card"], a["shot"]) != (b["card"], b["shot"]):
                    raise ValueError("Mismatched start")
                sa, sb = rally_outcomes(a["events"]), rally_outcomes(b["events"])
                if not sa and not sb:
                    continue
                if not sa or not sb:
                    raise ValueError("First playable ball changed before the arm acted")
                openings += 1
                if sa[0]["legal"] != sb[0]["legal"]:
                    received_a, result_a = check_point(arena, cad, a)
                    received_b, result_b = check_point(arena, cad, b)
                    stop = a["placements"]["delivered"][0]["far_contact"]["step"] + 1
                    if received_a != received_b or a["actions"][:stop] != b["actions"][:stop]:
                        raise ValueError("Opening intervention saw a different physical ball")
                    changes.append(dict(id=stock["id"], stock=result_a, carried=result_b))
                break
    if openings != 12:
        raise ValueError("Missed an official opening")
    _write(course.ROOT / "all-changed-held-openings.json", dict(protocol=_hash(course.PLAN),
           sources={k: _hash(path) for k, path in src.items()}, openings=openings, changes=changes))
    print([(r["id"], r["stock"]["first"]["legal"], r["carried"]["first"]["legal"]) for r in changes])


if __name__ == "__main__":
    main()
