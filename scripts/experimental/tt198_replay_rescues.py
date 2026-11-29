"""Replay every physically matched outcome flip in the first reuse-credit course."""

from . import tt198_reused_motion_credit as trial
from .tt4_transfer_trial import _hash, _read, _write
from .tt39_rally_witness import witness


def run():
    cards = _read(trial.PLAN)["practice"]
    files = [trial.course.ROOT / "live-24.json.gz", trial.ROOT / "live.json.gz"]
    ds = [_read(p) for p in files]
    if any(d["cards"][:len(cards)] != cards or len(d["rows"]) != len(cards) for d in ds):
        raise ValueError("Different physical assignment")
    flips = []
    for i, card in enumerate(cards):
        rows = [d["rows"][i] for d in ds]
        outcomes = []
        legs = [r["placements"]["delivered"] for r in rows]
        for j, (a,b) in enumerate(zip(*legs)):
            if not a.get("near_bounce") or a["near_bounce"] != b.get("near_bounce") or a["far_contact"] != b["far_contact"]:
                continue
            paid = [bool(x["near_landed"]) for x in (a,b)]
            if paid[0] != paid[1]:
                answered = [j+1 < len(ll) and bool(ll[j+1].get("near_bounce")) for ll in legs]
                outcomes.append(dict(leg=j, paid=paid, answered=answered))
        if outcomes:
            witnesses = {}
            for mode, path in zip(("ordinary","reuse"), files, strict=True):
                out = trial.ROOT / f"matched-{card['id']}-{mode}.json"
                witness(path, card["id"], out, False, i)
                w = _read(out)
                if w["clearance"]["penetration_samples"] or w["launches"] != 1:
                    raise ValueError("Native replay failed")
                witnesses[mode] = dict(own=w["own"], opponent=w["opponent"], samples=w["clearance"]["samples"],
                                       result=out.name, sha256=_hash(out))
            flips.append(dict(id=card["id"], outcomes=outcomes, witnesses=witnesses))
    comparison = _read(trial.ROOT / "results.json")["paired"]["shared"]["outcomes"]
    expected = sum(comparison.get(k,0) for k in ("1_to_0", "0_to_1"))
    if sum(len(g["outcomes"]) for g in flips) != expected:
        raise ValueError("Missing matched change")
    qualifies = any(v["paid"] == [False,True] and v["answered"][1] for g in flips for v in g["outcomes"])
    _write(trial.ROOT / "verified-rescues.json", dict(games=flips, confirmed_answered_rescue=qualifies))


if __name__ == "__main__":
    run()
