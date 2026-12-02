"""Look for already witnessed alternative joint actions on the same low-middle ball."""
from pathlib import Path

import numpy as np

from . import tt330_ordinary_proof as exam
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write


ROOT = exam.ROOT / "later-body"


def action_through_approach(row, offer):
    stop = (offer["near_contact"] or row["events"][-1])["time"]
    return digest_json(row["actions"][:int(np.ceil(stop*60))])


def run():
    targets = {}
    source_docs = _read(exam.ROOT / "pooled-stock.json")["inputs"]
    for path in map(Path, source_docs):
        doc = _read(path)
        geo_path = (exam.ROOT / "stock.json.gz" if path.parent == exam.exam.full.ROOT
                    else path.parent / "coverage" / path.name)
        if _hash(geo_path) != source_docs[str(path)]["replay"]:
            raise ValueError("Spatial witness changed")
        geo = _read(geo_path)
        for row, game in zip(doc["rows"], geo["games"], strict=True):
            offers = row["placements"]["delivered"]
            for q, o in zip([q for q in game["requests"] if q["delivery"]], offers, strict=True):
                x, _, z = q["xyz"]
                if o["leg"] and not q["paid"] and abs(x) <= .25 and z < 1:
                    h = arrival(row["events"], o)
                    if h in targets:
                        raise ValueError("Two distinct starting releases have an identical later miss")
                    targets[h] = dict(source=str(path), release=row["shot"]["id"], leg=o["leg"],
                                      touched=bool(o["near_contact"]), exact_incoming=h,
                                      baseline_actions=action_through_approach(row, o), alternatives={})
    # Historical full and bounded controller comparisons stored at each experiment root.
    # Include the two additional complete-point archives that are nested under a subfolder.
    folder = Path("artifacts")
    paths = sorted(f for i in range(273, 333) for d in folder.glob(f"tt{i}_*") for f in d.glob("*.json.gz"))
    paths += [exam.exam.ROOT / "feedback.json.gz",
              folder / "tt326_left_later_supply/common-reply/full/mixed.json.gz"]
    release_ids = {v["release"] for v in targets.values()}
    used = {}
    for path in paths:
        doc = _read(path)
        if not isinstance(doc, dict) or not doc.get("cards"):
            continue
        relevant = [r for r in doc.get("rows", []) if isinstance(r,dict) and isinstance(r.get("shot"), dict)
                    and r["shot"].get("id") in release_ids and {"placements", "events", "actions"} <= r.keys()]
        if not relevant:
            continue
        used[str(path)] = _hash(path)
        for r in relevant:
            offers = r["placements"]["delivered"]
            for i, o in enumerate(offers):
                if not o["leg"]:
                    continue
                h = arrival(r["events"], o)
                if h not in targets:
                    continue
                target = targets[h]
                if r["shot"]["id"] != target["release"] or o["leg"] != target["leg"]:
                    raise ValueError("Identical event fingerprint occurs in a different context")
                ah = action_through_approach(r, o)
                record = dict(touched=bool(o["near_contact"]), paid=bool(o["near_landed"]),
                              powered_reply=bool(o["near_landed"] and i+1 < len(offers)))
                d = target["alternatives"].setdefault(ah, dict(**record, sources=[]))
                if record["paid"] != d["paid"] or record["touched"] != d["touched"]:
                    raise ValueError("Same commands and physical arrival produced conflicting outcomes")
                d["powered_reply"] |= record["powered_reply"]
                d["sources"].append(str(path))
    for target in targets.values():
        if target["baseline_actions"] not in target["alternatives"]:
            raise ValueError("Baseline approach missing from scan")
    _write(ROOT / "archived-alternatives.json", dict(corpus=used, cases=list(targets.values())))


if __name__ == "__main__":
    run()
