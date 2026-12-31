"""CL2098. Pure schedule and public-streak audit independent of native integrations."""
from math import isfinite
from statistics import median

from . import new_matches98 as feed


def schedule(source):
    cards, fingerprints = [], {}
    seen = set()
    for i in range(source.starts):
        card, shot = source.serve(i,0)
        fp = feed.fingerprint(shot)
        if fp in seen or str(card["id"]) in fingerprints:
            raise ValueError("Duplicate opening")
        cards.append(card)
        seen.add(fp)
        fingerprints[str(card["id"])] = fp
    # Continuations are a counter-based stream, never sampled with replacement
    # from a shared reserve. Freeze their derivation in the study's code lock.
    return dict(recipe=source.recipe(), assessment=cards, fingerprints=fingerprints)


def check_point(pt, opening):
    """Recount alternation and credit using ordered public events, including no-feed."""
    times, end, previous = [], None, -1.
    for event in pt["events"]:
        time, kind = event["time"], event["kind"]
        if not isfinite(time) or time < previous or time < 0:
            raise ValueError("Nonchronological event")
        if end is not None and (kind != "separation" or time != previous):
            raise ValueError("Events after terminal")
        if kind == "legal_return":
            if event["side"] != (-1)**len(times):
                raise ValueError("Nonalternating legal returns")
            times.append(time)
        if kind in ("point","let","timeout"):
            end = {k:event[k] for k in ("kind","winner","reason","time","step") if k in event}
        previous = time
    if end is None or end["kind"]=="timeout":
        raise ValueError("Incomplete point")
    offers = len(times)//2
    if end["kind"] == "let":
        if offers:
            raise ValueError("Let after a physical delivery")
        reason = "let"
    elif end.get("winner") not in (-1,1):
        raise ValueError("No winner")
    elif not offers:
        reason = "no_playable_feed"
    else:
        reason = "arm_fault" if end["winner"]==-1 else "opponent_miss"
    earned = times[2::2]
    closing = opening+len(earned)
    expected = dict(opening_count=opening, closing_count=closing, counted_times=earned,
                    offers=offers, terminal=end, reason=reason)
    if any(pt[k]!=v for k,v in expected.items()):
        raise ValueError("Invalid streak credit or termination")
    placement = pt["placements"]
    delivered = placement["delivered"]
    if placement["card"]!=pt["card"] or len(delivered)!=offers:
        raise ValueError("Missing or substituted physical offers")
    for i,item in enumerate(delivered):
        if (item["leg"]!=i or item["near_bounce"]["time"]!=times[1+2*i] or not item["far_contact"]
                or bool(item["near_landed"])!=(i<len(earned)) or
                (item["near_landed"] and not item["near_contact"])):
            raise ValueError("Placement ledger disagrees with legal events")
    return closing, reason


def audit(source, i, game, seen):
    """All starts stay in the denominator. Report openings and rally replies separately."""
    count = legal_feeds = openings = replies = fallback = opening_fallback = 0
    if not game["points"] or game["complete"] is not True:
        raise ValueError("Unresolved streak")
    for j,pt in enumerate(game["points"]):
        card,shot = source.serve(i,j)
        fp = feed.fingerprint(shot)
        if pt["point_index"]!=j or pt["card"]!=card or pt["shot"]!=shot or fp in seen:
            raise ValueError("Repeated or substituted feed")
        seen.add(fp)
        count,reason = check_point(pt, count)
        if (reason=="arm_fault") != (j+1==len(game["points"])):
            raise ValueError("Only the first playable arm fault ends a streak")
        legal_feeds += any(e["kind"]=="legal_return" for e in pt["events"])
        openings += pt["offers"] > 0
        replies += max(0,pt["offers"]-1)
        for k,r in enumerate(pt["placements"]["requested"]):
            if r["leg"]!=k:
                raise ValueError("Out of sequence opponent request")
            if r.get("selected_index") not in (None,0):
                if k:
                    fallback += 1
                else:
                    opening_fallback += 1
    if game["returns"]!=count or replies>count:
        raise ValueError("Wrong game total")
    return dict(score=count, serves=j+1, legal_feeds=legal_feeds, openings=openings,
                no_feeds=j+1-openings, opponent_misses=openings-1, replies=replies,
                fallback=fallback, opening_fallback=opening_fallback)


def history(source, games):
    seen = set()
    rows = [audit(source,i,g,seen) for i,g in zip(range(source.starts),games,strict=True)]
    scores = [r["score"] for r in rows]
    totals = {k:sum(r[k] for r in rows) for k in rows[0]}
    ratio = totals["replies"]/totals["score"] if totals["score"] else None
    return dict(rows=rows, totals=totals, median=median(scores), best=max(scores),
                above_two=sum(x>2 for x in scores), zeros=scores.count(0), reply_fraction=ratio)
