"""Film the signed opening rescue and the signed opening regression at ordinary speed."""
from unittest.mock import patch

from . import tt482_comparison_film as film
from . import tt583_center_whole as study
from .tt4_transfer_trial import _read, _write, _hash


def render():
    whole = study.whole
    evidence = whole.ROOT / "independent-full-witness.json.gz"
    checked = {c["id"]: c for c in _read(evidence)["cases"]}
    deck = _read(whole.PLAN)["deck"]
    records, played, sources = [], [], []
    for raw in (2755, 9044):
        index = next(i for i,c in enumerate(deck["assessment"]) if c["id"] == raw)
        for role, name in (("stock","base"), ("center","trained")):
            path = whole.path("fresh", index, role)
            tape = _read(path)
            proof = checked[raw]["roles"][role]
            earlier, point = tape["points"][:-1], tape["points"][-1]
            if proof["source"] != _hash(path) or any(q["reason"] != "no_playable_feed" or q["counted_times"] for q in earlier):
                raise ValueError("Film must depict the entire earned stream on its verified playable serve")
            actual = point["card"]["id"]
            if role == "stock":
                played.append(actual)
            elif played[-1] != actual:
                raise ValueError("Different playable launch")
            records.append(dict(id=actual, role=name, value=proof["count"],
                                points=[dict(card=point["card"],shot=point["shot"],game=point)]))
            sources.append(dict(assigned=raw, played=actual, score=proof["count"], source=_hash(path),
                                skipped_zero_offer_points=len(earlier)))
    receipt = whole.ROOT / "comparison-film.json"
    with (whole.A.S.C.speed.fast_court(),patch.object(film.study.c,"rival",whole.A.S.C.NEAR.local.partner),
          patch.object(film.native.motor,"draw",whole.A.DRAW)):
        film.render_pairs(records,played,whole.ROOT/"opening-correction.mp4",("Retained arm","Learned correction"),receipt,_hash(evidence))
    _write(receipt,dict(_read(receipt),sources=sources))


if __name__ == "__main__":
    render()
