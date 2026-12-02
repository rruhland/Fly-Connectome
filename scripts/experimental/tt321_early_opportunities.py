"""Which already-good shots would an early, public weak-plan trigger interrupt?"""
from collections import Counter
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt321_early_opportunities")
SOURCES = (Path("artifacts/tt296_online_retention/held-fifo.json.gz"),
           Path("artifacts/tt307_carried_transfer/frozen.json.gz"),
           Path("artifacts/tt307_carried_transfer/before.json.gz"))


def opportunities(notes):
    strong = [bool(q.get("chosen") and q.get("robust") == 2) for q in notes]
    first_bounce = next((i for i, q in enumerate(notes) if q["bounced"]), None)
    return {
        "first_search_weak": 0 if notes and not strong[0] else None,
        "first_two_searches_weak": (1 if len(notes) >= 2 and not any(strong[:2])
                                    and 0 < notes[1]["tick"] - notes[0]["tick"] <= 6 else None),
        "first_three_searches_weak": (2 if len(notes) >= 3 and not any(strong[:3])
                                      and all(0 < notes[i]["tick"] - notes[i-1]["tick"] <= 6
                                              for i in (1, 2)) else None),
        "weak_through_first_observed_bounce": (
            first_bounce if first_bounce is not None and not any(strong[:first_bounce + 1]) else None),
    }


def run():
    rows = []
    games = []
    entrance = None
    for path in SOURCES:
        doc = _read(path)
        for row in doc["rows"]:
            if entrance is None:
                entrance = row["memory"]["before"]
            if row["memory"]["before"] != entrance or row["memory"]["after"] != entrance:
                raise ValueError("This measurement requires the same frozen entry model throughout")
            release = row["shot"]["id"]
            if release in games:
                raise ValueError("A recorded initial release was included twice")
            games.append(release)
            offers = row["placements"]["delivered"]
            for i, offer in enumerate(offers):
                start = offer["far_contact"]["time"]
                contact = offer["near_contact"]
                stop = (contact["time"] if contact else offers[i+1]["far_contact"]["time"]
                        if i+1 < len(offers) else row["events"][-1]["time"])
                notes = [q for q in row["searches"] if start <= q["tick"]/60 < stop]
                result = {}
                for name, idx in opportunities(notes).items():
                    if idx is None:
                        continue
                    note = notes[idx]
                    result[name] = dict(
                        tick=note["tick"], optical_xyz=note["p"], bounced=note["bounced"],
                        s_until_actual_contact=(stop - note["tick"]/60) if contact else None,
                        later_recovered_strong=any(n.get("chosen") and n.get("robust")==2 for n in notes[idx+1:]))
                rows.append(dict(release=release, leg=offer["leg"], source=str(path),
                                 outcome="paid" if offer["near_landed"] else "touched_fault" if contact else "untouched",
                                 decisions=result))
            if sum(bool(o["near_landed"]) for o in offers) != row["score"]["learner"]:
                raise ValueError("Missing scored offer")
    summary = {}
    for name in opportunities([]):
        selected = [(q, q["decisions"][name]) for q in rows if name in q["decisions"]]
        leads = [v["s_until_actual_contact"] for q,v in selected if v["s_until_actual_contact"] is not None]
        summary[name] = dict(offers=len(selected), releases=len({q["release"] for q,v in selected}),
                             outcomes=dict(Counter(q["outcome"] for q,v in selected)),
                             later_found_strong=dict(Counter(q["outcome"] for q,v in selected if v["later_recovered_strong"])),
                             touched_lead_s=np.quantile(leads,[.25,.5,.75]).tolist() if leads else None)
    ROOT.mkdir(exist_ok=True, parents=True)
    _write(ROOT/"results.json", dict(sources={str(p):_hash(p) for p in SOURCES}, entry=entrance,
           games=games, outcomes=dict(Counter(r["outcome"] for r in rows)), analysis=summary, rows=rows))


if __name__ == "__main__":
    run()
