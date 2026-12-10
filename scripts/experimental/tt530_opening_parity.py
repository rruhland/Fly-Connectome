"""Verify unchanged command and referee prefixes through the first scored response."""
import math
from pathlib import Path

from . import tt462_streak_witness as referee
from . import tt530_role_crossover as trial
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def first_receive(first, second):
    for one, two in zip(first["points"], second["points"]):
        if one["card"] != two["card"] or one["shot"] != two["shot"]:
            raise ValueError("Initial serve assignment changed")
        stats = referee.native_stats(one["events"])
        if not stats["opening_delivered"]:
            if any(digest_json(one[k]) != digest_json(two[k]) for k in ("events","actions","placements")):
                raise ValueError("Nonplayable opening changed")
            continue
        # At an opening loss without a legal placement the ledger closes on
        # the terminal event. At a legal opening it closes on the first award.
        paid = bool(stats["near_score_times"])
        until = stats["near_score_times"][0] if paid else one["terminal"]["time"]
        stop = math.ceil(until * 60 - 1e-8)
        visible = [[e for e in q["events"] if e["time"] <= until] for q in (one,two)]
        command_hash = [digest_json(q["actions"][:stop]) for q in (one,two)]
        if command_hash[0] != command_hash[1] or visible[0] != visible[1]:
            raise ValueError(f"Opening changed on {one['card']['id']}")
        return dict(paid=paid, seconds=until, signed_clocks=stop, actions=command_hash[0],
                    events=digest_json(visible[0]), serve=one["card"]["id"])
    raise ValueError("Missing played opening")


def panel(left, right, n=24):
    rows = []
    for i in range(n):
        f,g = Path(left.format(i=i)),Path(right.format(i=i))
        row = first_receive(_read(f), _read(g))
        rows.append(dict(index=i, left_sha256=_hash(f), right_sha256=_hash(g), **row))
    return dict(identical=len(rows), paid=sum(r["paid"] for r in rows),
                signed_clocks=sum(r["signed_clocks"] for r in rows), cases=rows)


if __name__ == "__main__":
    src, rec = trial.source.ROOT,trial.ROOT
    results = dict(development_stock_vs_later=panel(str(src/"streak-{i:02d}-stock.json.gz"),
                                                    str(rec/"later/streak-{i:02d}-shadow.json.gz")),
                   development_all_vs_opening=panel(str(src/"streak-{i:02d}-shadow.json.gz"),
                                                    str(rec/"opening/streak-{i:02d}-shadow.json.gz")))
    if (rec/"fresh/results.json").exists():
        results["fresh_stock_vs_later"] = panel(str(rec/"fresh/streak-{i:02d}-stock.json.gz"),
                                               str(rec/"fresh/streak-{i:02d}-shadow.json.gz"))
    _write(rec/"opening-parity.json",results)
    print([(k,v["identical"],v["paid"]) for k,v in results.items()])
