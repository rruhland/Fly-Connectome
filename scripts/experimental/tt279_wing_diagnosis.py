"""Audit matched incoming and outgoing prefixes from archived TT275 normal games."""
from collections import Counter

from . import tt279_wing_memory_cause as base
from .tt4_transfer_trial import _hash, _read, _write


OUT = base.ROOT / "normal-divergence.json"
BEFORE = base.lesson.prior.ROOT / "carried.json.gz"
AFTER = base.lesson.ROOT / "after-full.json.gz"


def response(row, offer):
    touch = offer["near_contact"]
    if not touch:
        return dict(separated=None, legal=None)
    start = next(i for i, e in enumerate(row["events"]) if e == touch)
    removed = next((t for t in row["events"][start+1:] if t["kind"] == "separation"), None)
    legal = next((t for t in row["events"][start+1:]
                  if t["kind"] == "legal_return" and t["side"] == 1), None)
    return dict(separated=removed, legal=legal if offer["near_landed"] else None)


def look(offer):
    return dict(leg=offer["leg"], sector=offer["selected_sector"], arrival=offer["receive_line"],
                touched=bool(offer["near_contact"]), paid=offer["near_landed"],
                sha256=base.validator.fingerprint(offer))


def compare(card, a, b):
    pair = (a, b)
    streams = [r["placements"]["delivered"] for r in pair]
    shared, fork, next_arrival = [], None, None
    for oa, ob in zip(*streams):
        ma, mb = map(look, (oa, ob))
        if ma["sha256"] != mb["sha256"]:
            next_arrival = [ma, mb]
            break
        if ma["leg"] != mb["leg"] or ma["sector"] != mb["sector"]:
            raise ValueError("Exact incoming changed its nominal identity")
        near = [response(r, o) for r, o in zip(pair, (oa, ob), strict=True)]
        item = dict(leg=ma["leg"], sector=ma["sector"], sha256=ma["sha256"],
                    touched=[ma["touched"], mb["touched"]], paid=[ma["paid"], mb["paid"]],
                    exact_separation=near[0]["separated"] == near[1]["separated"],
                    exact_legal_return=near[0]["legal"] == near[1]["legal"])
        shared.append(item)
        if fork is None and not (item["exact_separation"] and item["exact_legal_return"]):
            fork = dict(**item, near=near)
    end = []
    for row, stream in zip(pair, streams, strict=True):
        end.append(dict(point=next((e for e in reversed(row["events"]) if e["kind"] == "point"), None),
                        final_arrival=look(stream[-1]) if stream else None))
    return dict(id=card["id"], near=[r["score"]["learner"] for r in pair],
                far=[r["score"]["opponent"] for r in pair],
                prefix=shared, earliest_response_fork_on_prefix=fork,
                next_different_arrival=next_arrival, terminal=end)


def report():
    a,b=(_read(f) for f in (BEFORE, AFTER))
    if a["cards"] != b["cards"] or a["cap"] != b["cap"]:
        raise ValueError("Changed archived comparison")
    games = [compare(c, x, y) for c,x,y in zip(a["cards"],a["rows"],b["rows"],strict=True)]
    changes = Counter(tuple(t["paid"]) for r in games for t in r["prefix"])
    losses = [r for r in games if r["near"][1] < r["near"][0]]
    _write(OUT, dict(sources={str(f):_hash(f) for f in (BEFORE, AFTER)}, games=games,
                     matched_prefix_pay={f"{int(q[0])}_to_{int(q[1])}":n for q,n in sorted(changes.items())},
                     lost_games=[r["id"] for r in losses],
                     losses_started_with_two_paid_but_nonidentical_responses=[r["id"] for r in losses
                         if (r["earliest_response_fork_on_prefix"] or {}).get("paid") == [True,True]
                         and r["next_different_arrival"]],
                     scope="Archive only. Describes whether score divergence follows changed legal strokes and altered "
                           "offers. Does not identify which membership changes cause normal-game regression or whether "
                           "later receiving after a different recovery pose contributes."))
    for r in losses:
        f = r["earliest_response_fork_on_prefix"]
        print(r["id"],r["near"],len(r["prefix"]), (f["leg"],f["sector"],f["paid"]) if f else None,
              [(w["leg"], w["sector"]) for w in (r["next_different_arrival"] or [])],
              [(w["final_arrival"]["sector"],w["final_arrival"]["touched"]) for w in r["terminal"]],flush=True)


if __name__ == "__main__":
    report()
